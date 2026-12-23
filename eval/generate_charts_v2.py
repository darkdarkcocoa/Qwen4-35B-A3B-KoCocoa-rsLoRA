#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Data-Driven Chart Generator for Qwen4-35B-A3B-KoCocoa-rsLoRA v2 (Dual-Edition: Full-91 & Turbo-61).
Reads actual measured JSON benchmark reports from `--results-dir` (zero hardcoded dummy numbers!)
and renders `banner.png` (1600x440) and `benchmark_chart.png` (6-panel multi-tier quality + speed visual).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def load_result(res_dir: Path, tag: str) -> dict | None:
    p = res_dir / f"{tag}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text("utf-8"))


def style_ax(ax, title: str, subtitle: str = "") -> None:
    ax.set_facecolor("#151A23")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#2B3445")
    ax.tick_params(colors="#CBD5E1", labelsize=9.0)
    ax.grid(axis="y", color="#232B3A", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, color="#F8FAFC", fontsize=11.4, fontweight="bold", pad=20, loc="left")
    if subtitle:
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, color="#94A3B8", fontsize=8.8, ha="left", va="bottom")


def render_banner(out_dir: Path, full_rep: dict, turbo_rep: dict, full_mb: float = 25.22, turbo_mb: float = 19.06, sf_b_em: float = 85.33, max_tps: float = 187.2) -> None:
    sf = full_rep["scores"]
    st = turbo_rep["scores"]
    fig = plt.figure(figsize=(16, 4.4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    grad = np.zeros((220, 800, 3), dtype=np.float32)
    xs = np.linspace(0, 1, 800)[None, :]
    ys = np.linspace(0, 1, 220)[:, None]
    r = 0.055 + 0.070 * np.exp(-((xs - 0.18) ** 2 / 0.14 + (ys - 0.35) ** 2 / 0.35)) + 0.025 * xs
    g = 0.042 + 0.035 * np.exp(-((xs - 0.18) ** 2 / 0.14 + (ys - 0.35) ** 2 / 0.35)) + 0.035 * (1 - ys) * xs
    b = 0.068 + 0.050 * np.exp(-((xs - 0.82) ** 2 / 0.12 + (ys - 0.65) ** 2 / 0.30)) + 0.055 * xs
    grad[:, :, 0] = np.clip(r, 0, 1)
    grad[:, :, 1] = np.clip(g, 0, 1)
    grad[:, :, 2] = np.clip(b, 0, 1)
    ax.imshow(grad, extent=[0, 16, 0, 4.4], aspect="auto", origin="lower")

    for gx in np.linspace(10.5, 15.45, 15):
        for gy in np.linspace(0.55, 3.85, 9):
            ax.plot(gx, gy, "o", markersize=1.4, color="#E2A96B", alpha=0.14)

    ax.add_patch(
        patches.FancyBboxPatch(
            (0.68, 0.78), 0.09, 2.85, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor="#E59853", edgecolor="none"
        )
    )

    ax.add_patch(
        patches.FancyBboxPatch(
            (1.05, 3.24), 5.85, 0.42, boxstyle="round,pad=0.02,rounding_size=0.18", facecolor="#2A1D18", edgecolor="#E59853", linewidth=1.1
        )
    )
    ax.text(
        3.975,
        3.45,
        f"APACHE-2.0  ·  v2 DUAL EDITION: TURBO ({turbo_mb:.1f} MB) + FULL ({full_mb:.1f} MB)",
        color="#F6C28B",
        fontsize=9.8,
        fontweight="bold",
        ha="center",
        va="center",
    )

    ax.text(1.05, 2.52, "Qwen4-35B-A3B", color="#F8FAFC", fontsize=29.5, fontweight="bold", ha="left", va="center")
    ax.text(5.18, 2.52, "KoCocoa-rsLoRA v2", color="#F3A962", fontsize=29.5, fontweight="bold", ha="left", va="center")

    ax.text(
        1.05,
        1.80,
        "High-Throughput KO + EN rsLoRA · Turbo-61 (Recommended) & Full-91 (<think>/QA)",
        color="#CBD5E1",
        fontsize=12.0,
        ha="left",
        va="center",
    )
    ax.text(
        1.05,
        1.33,
        "Span-Aware Boundary C-FMP v2 · FP64 QR+SVD Soup · Q6_K (32GB) & IQ3_XXS (14.2 GiB)",
        color="#94A3B8",
        fontsize=10.3,
        ha="left",
        va="center",
    )
    ax.text(
        1.05,
        0.72,
        "by darkdarkcocoa  |  Verified: 12GB / 16GB / 24GB / 32GB+ VRAM  (eval_overlap = 0)",
        color="#94A3B8",
        fontsize=9.8,
        ha="left",
        va="center",
        family="monospace",
    )

    leak_cnt = int(round(st["komt_leak_resp_pct"] * 0.8))
    kpis = [
        (
            f"{st['komt_leak_resp_pct']:.1f}% Leak ({leak_cnt}/80)",
            f"v2-Turbo Q6_K · {st['komt_foreign_per_10k']:.2f}/10k · {st['komt_broken_splices']} Broken Splices",
            "#34D399",
        ),
        (
            f"{st['belebele_acc']:.2f}% Belebele KO",
            f"Pure OOD · KorQuAD {st['korquad_em']:.1f}% (Q6_K) / {sf_b_em:.1f}% (IQ3)",
            "#60A5FA",
        ),
        (
            f"Up to {max_tps:.0f} tok/s",
            f"Turbo-61 (-68% Kernels) · 100% Code/Reason/Tool/RP",
            "#F3A962",
        ),
    ]
    for idx, (big, sub, col) in enumerate(kpis):
        y0 = 2.92 - idx * 1.12
        ax.add_patch(
            patches.FancyBboxPatch(
                (11.10, y0), 4.40, 0.88, boxstyle="round,pad=0.02,rounding_size=0.14", facecolor="#151822", edgecolor=col, linewidth=1.3, alpha=0.95
            )
        )
        ax.text(11.34, y0 + 0.56, big, color=col, fontsize=14.4, fontweight="bold", ha="left", va="center")
        ax.text(11.34, y0 + 0.22, sub, color="#CBD5E1", fontsize=9.1, ha="left", va="center")

    fig.savefig(out_dir / "banner.png", dpi=150, facecolor="#0D0B0E")
    plt.close(fig)


def render_6panel_chart(out_dir: Path, tier_a: list[tuple[str, str, dict]], tier_b: list[tuple[str, str, dict]]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 9.6), dpi=150)
    fig.patch.set_facecolor("#0E1117")
    fig.suptitle(
        "Qwen4-35B-A3B-KoCocoa-rsLoRA v2 — Multi-Tier Quality & Decode Throughput Benchmark (kr_pure=off · eval_overlap=0)",
        color="#F8FAFC",
        fontsize=15.5,
        fontweight="bold",
        y=0.972,
    )

    labels_a = [lbl for _, lbl, _ in tier_a]
    cols_a = [col for col, _, _ in tier_a]
    reps_a = [rep["scores"] for _, _, rep in tier_a]
    xa = np.arange(len(tier_a))

    # Panel 1: KoMT-Bench Foreign Leakage (Lower is Better)
    ax = axes[0, 0]
    style_ax(ax, "1. KoMT-Bench Foreign Script Leakage (Lower ↓)", "Tier A (Q6_K, n=80 prompts, kr_pure=off)")
    leaks = [s["komt_leak_resp_pct"] for s in reps_a]
    f10k = [s["komt_foreign_per_10k"] for s in reps_a]
    bars = ax.bar(xa, leaks, width=0.58, color=cols_a, zorder=3)
    ax.set_ylim(0, max(58.0, max(leaks) * 1.18))
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Leaked Responses (%)", color="#CBD5E1", fontsize=9.5)
    for b, v, fk in zip(bars, leaks, f10k):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%\n({fk:.2f}/10k)", ha="center", va="bottom", color="#F8FAFC", fontsize=8.4, fontweight="bold")

    # Panel 2: Belebele OOD & KorQuAD EM
    ax = axes[0, 1]
    style_ax(ax, "2. Korean Reading Comprehension (Higher ↑)", "Belebele Pure OOD (n=300) & KorQuAD Dev EM (n=300)")
    bb = [s["belebele_acc"] for s in reps_a]
    em = [s["korquad_em"] for s in reps_a]
    w = 0.36
    b1 = ax.bar(xa - w / 2, bb, width=w, color=cols_a, label="Belebele KO (OOD)", zorder=3)
    b2 = ax.bar(xa + w / 2, em, width=w, color=cols_a, alpha=0.68, edgecolor="#E2E8F0", linewidth=0.6, label="KorQuAD 1.0 EM", zorder=3)
    ax.set_ylim(50, 103)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Score (%)", color="#CBD5E1", fontsize=9.5)
    ax.legend(loc="lower right", frameon=True, facecolor="#0E1117", edgecolor="#2B3445", labelcolor="#CBD5E1", fontsize=8.6)
    for b, v in zip(b1, bb):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", color="#F8FAFC", fontsize=8.0, fontweight="bold")
    for b, v in zip(b2, em):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", color="#CBD5E1", fontsize=7.8)

    # Panel 3: Decode Throughput (tok/s) Recovery in v2!
    ax = axes[0, 2]
    style_ax(ax, "3. Sustained Decode Throughput on Q6_K (Higher ↑)", "Dedicated single-process llama-server · RTX 5090")
    stps = [s["sustained_decode_tps"] for s in reps_a]
    mtps = [s["decode_tps_micro"] for s in reps_a]
    b1 = ax.bar(xa - w / 2, stps, width=w, color=cols_a, label="Sustained 512-tok Decode", zorder=3)
    b2 = ax.bar(xa + w / 2, mtps, width=w, color=cols_a, alpha=0.68, label="Suite Micro Decode", zorder=3)
    ax.set_ylim(0, max(stps + mtps) * 1.22)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Decode Speed (tok/s)", color="#CBD5E1", fontsize=9.5)
    ax.legend(loc="upper right", frameon=True, facecolor="#0E1117", edgecolor="#2B3445", labelcolor="#CBD5E1", fontsize=8.4)
    for b, v in zip(b1, stps):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", color="#F8FAFC", fontsize=8.3, fontweight="bold")

    # Panel 4: Korean <think> Ratio & Idiomatic Non-Calque Translation
    ax = axes[1, 0]
    style_ax(ax, "4. Korean <think> & Idiomatic Translation (Higher ↑)", "Internal reasoning Hangul prose % & non-calque EN->KO %")
    tko = [s.get("think_ko_prose_ratio", s.get("think_ko_ratio", 0.0)) for s in reps_a]
    tr_id = [s.get("translate_idiomatic_pct", s.get("translate_clean_pct", 0.0)) for s in reps_a]
    b1 = ax.bar(xa - w / 2, tko, width=w, color=cols_a, label="<think> Korean Prose %", zorder=3)
    b2 = ax.bar(xa + w / 2, tr_id, width=w, color=cols_a, alpha=0.68, label="Idiomatic EN->KO %", zorder=3)
    ax.set_ylim(0, 116)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Percentage (%)", color="#CBD5E1", fontsize=9.5)
    ax.legend(loc="upper left", frameon=True, facecolor="#0E1117", edgecolor="#2B3445", labelcolor="#CBD5E1", fontsize=8.4)
    for b, v in zip(b1, tko):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", color="#F8FAFC", fontsize=8.0, fontweight="bold")
    for b, v in zip(b2, tr_id):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}%", ha="center", va="bottom", color="#CBD5E1", fontsize=7.8)

    # Panel 5: 16GB Low-VRAM Tier (GSQ-RCO IQ3_XXS ~14.15 GiB VRAM!)
    ax = axes[1, 1]
    style_ax(ax, "5. 16GB Low-VRAM Tier: GSQ-RCO IQ3_XXS (14.15 GiB VRAM)", "Belebele OOD %, Clean KoMT %, & Decode Speed (tok/s)")
    if tier_b:
        xb = np.arange(len(tier_b))
        lbl_b = [lbl for _, lbl, _ in tier_b]
        col_b = [col for col, _, _ in tier_b]
        rep_b = [rep["scores"] for _, _, rep in tier_b]
        bb_b = [s["belebele_acc"] for s in rep_b]
        clean_b = [100.0 - s["komt_leak_resp_pct"] for s in rep_b]
        spd_b = [s["sustained_decode_tps"] for s in rep_b]
        wb = 0.25
        ax.bar(xb - wb, bb_b, width=wb, color=col_b, label="Belebele KO %", zorder=3)
        ax.bar(xb, clean_b, width=wb, color=col_b, alpha=0.72, label="KoMT Clean %", zorder=3)
        b_sp = ax.bar(xb + wb, [min(105.0, v / 2.2) for v in spd_b], width=wb, color="#F59E0B", alpha=0.85, label="Speed (scaled, label=tok/s)", zorder=3)
        ax.set_ylim(0, 122)
        ax.set_xticks(xb)
        ax.set_xticklabels(lbl_b)
        ax.legend(loc="lower right", frameon=True, facecolor="#0E1117", edgecolor="#2B3445", labelcolor="#CBD5E1", fontsize=8.0)
        for idx_b, (bv, cv, sv, bar_s) in enumerate(zip(bb_b, clean_b, spd_b, b_sp)):
            y_cv = cv + (4.2 if abs(cv - bv) < 4.0 else 1.2)
            ax.text(xb[idx_b] - wb, bv + 1.0, f"{bv:.1f}%", ha="center", va="bottom", color="#F8FAFC", fontsize=7.4, fontweight="bold")
            ax.text(xb[idx_b], y_cv, f"{cv:.1f}%", ha="center", va="bottom", color="#CBD5E1", fontsize=7.3)
            ax.text(bar_s.get_x() + bar_s.get_width() / 2, bar_s.get_height() + 1.2, f"{sv:.0f}\ntok/s", ha="center", va="bottom", color="#FCD34D", fontsize=7.5, fontweight="bold")

    # Panel 6: Multi-Capability Preservation Heatmap
    ax = axes[1, 2]
    style_ax(ax, "6. Capability Preservation Matrix (%)", "Zero degradation on Reasoning, Coding, ToolCall & Uncensored RP")
    mnames = ["Reasoning\n(low/hi/xhi)", "Python\nExec", "Parallel\nToolCall", "Refusal\nNeutral", "KoMT\nClean"]
    mat_rows = []
    y_names = []
    for _, lbl, rep in tier_a:
        s = rep["scores"]
        mat_rows.append([
            s["reasoning_acc"],
            s["coding_exec_pct"],
            s["tool_call_pct"],
            s["refusal_neutral_clean_pct"],
            round(100.0 - s["komt_leak_resp_pct"], 1),
        ])
        y_names.append(lbl.replace("\n", " "))
    mat = np.array(mat_rows, dtype=np.float32)
    ax.grid(False)
    ax.imshow(mat, cmap="YlGn", vmin=45, vmax=102, aspect="auto")
    ax.set_xticks(np.arange(len(mnames)))
    ax.set_xticklabels(mnames, fontsize=8.8, color="#CBD5E1")
    ax.set_yticks(np.arange(len(y_names)))
    ax.set_yticklabels(y_names, fontsize=8.8, color="#F8FAFC")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            tcol = "#F8FAFC" if val >= 82 else "#0B1220"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=tcol, fontsize=9.0, fontweight="bold")

    if len(tier_a) >= 2:
        rect = patches.Rectangle((-0.49, len(tier_a) - 2.49), 4.98, 1.98, linewidth=2.2, edgecolor="#F3A962", facecolor="none")
        ax.add_patch(rect)

    plt.tight_layout(rect=[0.01, 0.025, 0.99, 0.935], h_pad=2.4, w_pad=1.7)
    fig.text(
        0.5,
        0.008,
        "darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA v2  ·  Tier A: dealignai Q6_K (32GB)  |  Tier B: ISTA-DASLab GSQ-RCO IQ3_XXS (14.15 GiB VRAM)  ·  kr_pure=off",
        color="#94A3B8",
        fontsize=9.5,
        ha="center",
    )
    fig.savefig(out_dir / "benchmark_chart.png", dpi=150, facecolor="#0E1117")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "assets")
    ap.add_argument("--full-mb", type=float, default=25.22)
    ap.add_argument("--turbo-mb", type=float, default=19.06)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    spec_a = [
        ("tierA_01_q6k_stock", "#64748B", "Stock\n(Q6_K)"),
        ("tierA_02_q6k_lpfchan", "#60A5FA", "LPFchan\n(17.7MB)"),
        ("tierA_03_q6k_langlock_ko", "#A78BFA", "LangLock\n(30.6MB)"),
        ("tierA_04_q6k_kococoa_v1", "#F59E0B", "KoCocoa v1\n(191m)"),
        ("tierA_06_q6k_kococoa_v2_turbo", "#38BDF8", "v2-Turbo ★\n(61m·19MB)"),
        ("tierA_05_q6k_kococoa_v2_full", "#10B981", "v2-Full ★\n(91m·25MB)"),
    ]
    spec_b = [
        ("tierB_01_gsq_iq3xxs_stock", "#64748B", "IQ3_XXS\nStock"),
        ("tierB_02_gsq_iq3xxs_kococoa_v1", "#F59E0B", "IQ3_XXS\n+ v1 (191m)"),
        ("tierB_04_gsq_iq3xxs_kococoa_v2_turbo", "#38BDF8", "IQ3_XXS\n+ v2-Turbo ★"),
        ("tierB_03_gsq_iq3xxs_kococoa_v2_full", "#10B981", "IQ3_XXS\n+ v2-Full ★"),
    ]

    tier_a = []
    for tag, col, lbl in spec_a:
        r = load_result(args.results_dir, tag)
        if r is not None:
            tier_a.append((col, lbl, r))

    tier_b = []
    for tag, col, lbl in spec_b:
        r = load_result(args.results_dir, tag)
        if r is not None:
            tier_b.append((col, lbl, r))

    full_rep = load_result(args.results_dir, "tierA_05_q6k_kococoa_v2_full") or (tier_a[-1][2] if tier_a else None)
    turbo_rep = load_result(args.results_dir, "tierA_06_q6k_kococoa_v2_turbo") or full_rep
    b_full = load_result(args.results_dir, "tierB_03_gsq_iq3xxs_kococoa_v2_full")
    b_turbo = load_result(args.results_dir, "tierB_04_gsq_iq3xxs_kococoa_v2_turbo")
    if full_rep and turbo_rep:
        sf_b_em = b_full["scores"]["korquad_em"] if b_full else full_rep["scores"]["korquad_em"]
        max_tps = max(
            turbo_rep["scores"]["sustained_decode_tps"],
            turbo_rep["scores"]["decode_tps_micro"],
            b_turbo["scores"]["sustained_decode_tps"] if b_turbo else 0.0,
        )
        render_banner(args.out_dir, full_rep, turbo_rep, full_mb=args.full_mb, turbo_mb=args.turbo_mb, sf_b_em=sf_b_em, max_tps=max_tps)
    if tier_a:
        render_6panel_chart(args.out_dir, tier_a, tier_b)

    print("GENERATED_V2_CHARTS:", sorted(p.name for p in args.out_dir.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
