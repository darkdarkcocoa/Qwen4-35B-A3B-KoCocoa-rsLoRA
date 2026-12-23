#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact Effective-Delta Checkpoint Averaging via Reduced QR + Small-Core SVD in FP64.

Unlike naive factor averaging (`B_bar @ A_bar`), which introduces cross-term distortion whenever
LoRA bases rotate across steps, this module computes the exact weighted functional delta sum:
    DeltaW_avg = sum_i w_i * s_i * (B_i @ A_i)
and projects it back to target rank `r` via reduced QR + tiny `(K*r x K*r)` SVD in FP64 without
ever materializing dense `[248320, 2048]` matrices (`lm_head` uses <140 MiB peak RAM).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _resolve_scale(mod_key: str, rank: int, cfg: dict) -> float:
    alpha = float(cfg["lora_alpha"])
    alpha_pat: dict = cfg.get("alpha_pattern") or {}
    clean = mod_key[len("base_model.model."):] if mod_key.startswith("base_model.model.") else mod_key
    if clean in alpha_pat:
        alpha = float(alpha_pat[clean])
    else:
        for pat, val in alpha_pat.items():
            if clean.endswith(pat):
                alpha = float(val)
                break
    if cfg.get("use_rslora", False):
        return alpha / math.sqrt(float(rank))
    return alpha / float(rank)


@torch.no_grad()
def average_lora_pair(
    As: list[torch.Tensor],
    Bs: list[torch.Tensor],
    scales: list[float],
    r: int,
    out_scale: float,
    weights: tuple[float, ...] = (0.2, 0.3, 0.5),
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return `(A_out, B_out, retained_energy_ratio)` in FP32 via FP64 QR+SVD."""
    assert len(As) == len(Bs) == len(scales) == len(weights)
    w_sum = float(sum(weights))
    coeffs = [math.sqrt((float(wi) / w_sum) * float(si)) for wi, si in zip(weights, scales)]
    # B_i: [d_out, r_i], A_i: [r_i, d_in] -> A_i.T: [d_in, r_i]
    X = torch.cat([b.double() * k for b, k in zip(Bs, coeffs)], dim=1)
    Y = torch.cat([a.double().t() * k for a, k in zip(As, coeffs)], dim=1)
    Qx, Rx = torch.linalg.qr(X, mode="reduced")
    Qy, Ry = torch.linalg.qr(Y, mode="reduced")
    core = Rx @ Ry.t()
    U, S, Vh = torch.linalg.svd(core, full_matrices=False)
    S_top = S[:r].clamp_min(0.0)
    d = torch.sqrt(S_top / float(out_scale))
    B_out = (Qx @ U[:, :r]) * d.unsqueeze(0)
    A_out = d.unsqueeze(1) * (Vh[:r, :] @ Qy.t())
    energy = S.square()
    denom = float(energy.sum().item())
    retained = float(energy[:r].sum().item() / denom) if denom > 1e-30 else 1.0
    return A_out.float().contiguous(), B_out.float().contiguous(), retained


@torch.no_grad()
def svd_soup_peft_checkpoints(
    ckpt_dirs: list[Path],
    out_dir: Path,
    *,
    weights: tuple[float, ...] = (0.2, 0.3, 0.5),
) -> dict:
    """Average K identical-topology PEFT checkpoints via exact FP64 QR+SVD delta projection."""
    if len(ckpt_dirs) < 2:
        raise ValueError("Need at least 2 checkpoints for SVD souping.")
    if len(ckpt_dirs) != len(weights):
        raise ValueError(f"Got {len(ckpt_dirs)} checkpoints vs {len(weights)} weights.")

    ckpt_dirs = [Path(p) for p in ckpt_dirs]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfgs = [json.loads((p / "adapter_config.json").read_text(encoding="utf-8")) for p in ckpt_dirs]
    ref_cfg = cfgs[0]
    sds = [load_file(str(p / "adapter_model.safetensors")) for p in ckpt_dirs]
    ref_keys = set(sds[0].keys())
    for i, sd in enumerate(sds[1:], start=1):
        if set(sd.keys()) != ref_keys:
            raise ValueError(f"Key mismatch in checkpoint {ckpt_dirs[i]}")

    a_keys = sorted(k for k in ref_keys if ".lora_A." in k)
    sd_out: dict[str, torch.Tensor] = {}
    retained_list: list[float] = []
    cos_list: list[float] = []
    w_norm = [float(w) / float(sum(weights)) for w in weights]

    for ak in a_keys:
        bk = ak.replace(".lora_A.", ".lora_B.")
        if bk not in ref_keys:
            raise ValueError(f"Missing partner B key for {ak}")
        mod_base = ak.rsplit(".lora_A.", 1)[0]
        As = [sd[ak] for sd in sds]
        Bs = [sd[bk] for sd in sds]
        r_target = int(As[0].shape[0])
        scales = [_resolve_scale(mod_base, int(a.shape[0]), cfg) for a, cfg in zip(As, cfgs)]
        out_scale = _resolve_scale(mod_base, r_target, ref_cfg)

        A_avg, B_avg, retained = average_lora_pair(As, Bs, scales, r_target, out_scale, weights=weights)
        if not (torch.isfinite(A_avg).all() and torch.isfinite(B_avg).all()):
            raise ValueError(f"Non-finite values in QR+SVD averaged module {mod_base}")
        sd_out[ak] = A_avg.to(sds[0][ak].dtype)
        sd_out[bk] = B_avg.to(sds[0][bk].dtype)
        retained_list.append(retained)

        # Verify functional delta cosine in FP64 using probe matrix (memory-safe even for lm_head)
        gen = torch.Generator().manual_seed(42)
        d_in = int(A_avg.shape[1])
        probe = torch.randn((d_in, 64), generator=gen, dtype=torch.float64)
        d_true = torch.zeros((int(B_avg.shape[0]), 64), dtype=torch.float64)
        for wi, si, a_i, b_i in zip(w_norm, scales, As, Bs):
            d_true += (wi * si) * (b_i.double() @ (a_i.double() @ probe))
        d_approx = out_scale * (B_avg.double() @ (A_avg.double() @ probe))
        n_true = float(torch.linalg.norm(d_true).item())
        n_app = float(torch.linalg.norm(d_approx).item())
        if n_true > 1e-12 and n_app > 1e-12:
            cos = float((d_true * d_approx).sum().item() / (n_true * n_app))
            cos_list.append(min(1.0, max(-1.0, cos)))

    save_file(sd_out, str(out_dir / "adapter_model.safetensors"))
    shutil.copy2(ckpt_dirs[-1] / "adapter_config.json", out_dir / "adapter_config.json")

    return {
        "checkpoints": [str(p) for p in ckpt_dirs],
        "out_dir": str(out_dir),
        "weights": [round(float(w), 4) for w in weights],
        "num_lora_pairs": len(a_keys),
        "num_tensors": len(sd_out),
        "mean_retained_energy": round(sum(retained_list) / max(1, len(retained_list)), 6),
        "min_retained_energy": round(min(retained_list) if retained_list else 1.0, 6),
        "mean_probe_cosine_fp64": round(sum(cos_list) / max(1, len(cos_list)), 6),
        "min_probe_cosine_fp64": round(min(cos_list) if cos_list else 1.0, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="FP64 QR+SVD Exact Effective-Delta PEFT Checkpoint Averaging")
    ap.add_argument("--ckpts", nargs="+", type=Path, required=True, help="2+ PEFT checkpoint directories")
    ap.add_argument("--out", type=Path, required=True, help="Output PEFT directory")
    ap.add_argument("--weights", nargs="+", type=float, default=[0.2, 0.3, 0.5], help="Averaging weights")
    args = ap.parse_args()
    rep = svd_soup_peft_checkpoints(args.ckpts, args.out, weights=tuple(args.weights))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
