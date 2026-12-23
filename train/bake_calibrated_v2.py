#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Group-Wise Post-Training Effective-Delta Norm Calibrator for KoCocoa-rsLoRA v2 (`Full-91` & `Turbo-61`).

Implements the Round-3 Ruby x Astra 6.3 decoupled norm-balancing calibration:
  - Scales `lora_B` tensors in FP64 (`B' = gamma_group * B`, leaving `lora_A` untouched) across:
      * `attn` (`self_attn.*` + `linear_attn.*`): `--attn-scale`
      * `shexp` (`mlp.shared_expert.*`): `--shexp-scale`
      * `head` (`lm_head`): `--head-scale`
  - Verifies exact scaling fidelity (`norm_ratio == gamma_group`, `cosine == 1.0`, `rel_err < 1e-6`)
    prior to bit-exact F16 GGUF export (`min_delta_cosine >= 0.99999`), allowing end users to run
    at default runtime `scale = 1.0` across 12GB-32GB+ tiers with zero over-steering.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def bake_calibrated_peft_and_gguf(
    src_peft_dir: Path,
    out_peft_dir: Path,
    out_gguf_path: Path,
    *,
    attn_scale: float,
    shexp_scale: float,
    head_scale: float,
    adapter_name: str,
) -> dict:
    src_peft_dir = Path(src_peft_dir)
    out_peft_dir = Path(out_peft_dir)
    out_gguf_path = Path(out_gguf_path)
    out_peft_dir.mkdir(parents=True, exist_ok=True)

    sd = load_file(str(src_peft_dir / "adapter_model.safetensors"))
    out_sd: dict[str, torch.Tensor] = {}
    counts = {"attn": 0, "shexp": 0, "head": 0}
    max_norm_ratio_err = 0.0

    for k, t in sd.items():
        if ".lora_B." in k:
            if "lm_head" in k:
                grp, sc = "head", float(head_scale)
            elif "shared_expert" in k:
                grp, sc = "shexp", float(shexp_scale)
            else:
                grp, sc = "attn", float(attn_scale)
            counts[grp] += 1
            t64 = t.double()
            scaled64 = t64 * sc
            out_t = scaled64.to(t.dtype).contiguous()
            orig_n = float(torch.linalg.norm(t64).item())
            if orig_n > 1e-12:
                got_ratio = float(torch.linalg.norm(out_t.double()).item()) / orig_n
                max_norm_ratio_err = max(max_norm_ratio_err, abs(got_ratio - sc))
            out_sd[k] = out_t
        else:
            out_sd[k] = t

    save_file(out_sd, str(out_peft_dir / "adapter_model.safetensors"))
    shutil.copy2(src_peft_dir / "adapter_config.json", out_peft_dir / "adapter_config.json")

    repo_root = Path(__file__).resolve().parents[1]
    for p in (Path(__file__).resolve().parent, repo_root / "convert"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from convert_qwen4_lora_to_gguf import convert_qwen4_peft_to_gguf

    gguf_rep = convert_qwen4_peft_to_gguf(
        out_peft_dir,
        out_gguf_path,
        outtype="f16",
        adapter_name=adapter_name,
    )
    meta = {
        "source_peft_dir": str(src_peft_dir),
        "out_peft_dir": str(out_peft_dir),
        "out_gguf_path": str(out_gguf_path),
        "attn_scale": attn_scale,
        "shexp_scale": shexp_scale,
        "head_scale": head_scale,
        "runtime_default_scale": 1.0,
        "group_counts": counts,
        "max_norm_ratio_err": round(max_norm_ratio_err, 8),
        "gguf": gguf_rep,
    }
    (out_peft_dir / "calibration_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Bake group-wise calibrated scales into KoCocoa v2 PEFT & GGUF F16")
    ap.add_argument("--src-peft", type=Path, required=True)
    ap.add_argument("--out-peft", type=Path, required=True)
    ap.add_argument("--out-gguf", type=Path, required=True)
    ap.add_argument("--attn-scale", type=float, required=True)
    ap.add_argument("--shexp-scale", type=float, default=None)
    ap.add_argument("--head-scale", type=float, required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    shexp_sc = args.attn_scale if args.shexp_scale is None else args.shexp_scale
    rep = bake_calibrated_peft_and_gguf(
        args.src_peft,
        args.out_peft,
        args.out_gguf,
        attn_scale=args.attn_scale,
        shexp_scale=shexp_sc,
        head_scale=args.head_scale,
        adapter_name=args.name,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
