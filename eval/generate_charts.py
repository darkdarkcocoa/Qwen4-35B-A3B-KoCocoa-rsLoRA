#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the hero banner and 4-panel full-scale benchmark chart for Qwen4-35B-A3B-KoCocoa-rsLoRA."""
import argparse
import math
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

_ap = argparse.ArgumentParser(description="Generate banner.png and benchmark_chart.png")
_ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "assets")
_args = _ap.parse_args()
out_dir = _args.out_dir
out_dir.mkdir(parents=True, exist_ok=True)

# Use clean sans-serif font available on Linux
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# =========================================================
# 1. HERO BANNER (1600 x 440, dark cocoa / amber-gold aesthetic)
# =========================================================
fig = plt.figure(figsize=(16, 4.4), dpi=150)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 16)
ax.set_ylim(0, 4.4)
ax.axis("off")

# Deep dark cocoa gradient background
grad = np.zeros((220, 800, 3), dtype=np.float32)
xs = np.linspace(0, 1, 800)[None, :]
ys = np.linspace(0, 1, 220)[:, None]
# Rich dark espresso-slate (#0D0B0E -> #1A1216 -> #111622)
r = 0.055 + 0.065 * np.exp(-((xs - 0.18)**2 / 0.14 + (ys - 0.35)**2 / 0.35)) + 0.025 * xs
g = 0.045 + 0.032 * np.exp(-((xs - 0.18)**2 / 0.14 + (ys - 0.35)**2 / 0.35)) + 0.035 * (1 - ys) * xs
b = 0.065 + 0.045 * np.exp(-((xs - 0.82)**2 / 0.12 + (ys - 0.65)**2 / 0.30)) + 0.055 * xs
grad[:, :, 0] = np.clip(r, 0, 1)
grad[:, :, 1] = np.clip(g, 0, 1)
grad[:, :, 2] = np.clip(b, 0, 1)
ax.imshow(grad, extent=[0, 16, 0, 4.4], aspect="auto", origin="lower")

# Subtle decorative grid dots on right
for gx in np.linspace(10.6, 15.4, 15):
    for gy in np.linspace(0.55, 3.85, 9):
        ax.plot(gx, gy, "o", markersize=1.4, color="#E2A96B", alpha=0.14)

# Accent vertical bar
ax.add_patch(patches.FancyBboxPatch((0.68, 0.82), 0.09, 2.75, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor="#E59853", edgecolor="none"))

# Top pill badge
ax.add_patch(patches.FancyBboxPatch((1.05, 3.22), 4.45, 0.42, boxstyle="round,pad=0.02,rounding_size=0.18", facecolor="#2A1D18", edgecolor="#E59853", linewidth=1.1))
ax.text(3.275, 3.43, "APACHE-2.0  ·  33.05 MB STANDALONE GGUF + PEFT", color="#F6C28B", fontsize=10.5, fontweight="bold", ha="center", va="center")

# Main Title
ax.text(1.05, 2.52, "Qwen4-35B-A3B", color="#F8FAFC", fontsize=34, fontweight="bold", ha="left", va="center")
ax.text(5.75, 2.52, "KoCocoa-rsLoRA", color="#F3A962", fontsize=34, fontweight="bold", ha="left", va="center")

# Subtitle
ax.text(1.05, 1.78, "All-in-One Korean + English Specialized rsLoRA Adapter  ·  190 Dense + lm_head", color="#CBD5E1", fontsize=14.5, ha="left", va="center")
ax.text(1.05, 1.32, "Context-Aware Foreign-Mass Purity  ·  Refusal-Neutral  ·  Zero Companion LoRA Needed", color="#94A3B8", fontsize=12.5, ha="left", va="center")

# Author signature bottom-left
ax.text(1.05, 0.72, "by darkdarkcocoa   |   Verified on 3,480 Full-Scale RTX 5090 Runs (eval_overlap = 0)", color="#94A3B8", fontsize=11, ha="left", va="center", family="monospace")

# Right KPI highlight cards (3 stacked glass cards)
kpis = [
    ("1.2% Leak (1/80)", "Full KoMT-Bench · 0.70/10k · 0 Broken", "#34D399"),
    ("92.0% Belebele",   "Pure OOD Korean (276/300 · +11.0%p)",   "#60A5FA"),
    ("100% Preserved",   "Reasoning · Coding · ToolCall · Uncensored", "#F3A962"),
]
for idx, (big, sub, col) in enumerate(kpis):
    y0 = 2.92 - idx * 1.12
    ax.add_patch(patches.FancyBboxPatch((10.55, y0), 4.85, 0.88, boxstyle="round,pad=0.02,rounding_size=0.14", facecolor="#151822", edgecolor=col, linewidth=1.3, alpha=0.92))
    ax.text(10.82, y0 + 0.56, big, color=col, fontsize=15.5, fontweight="bold", ha="left", va="center")
    ax.text(10.82, y0 + 0.22, sub, color="#CBD5E1", fontsize=10.2, ha="left", va="center")

fig.savefig(out_dir / "banner.png", dpi=150, facecolor="#0D0B0E")
plt.close(fig)

# =========================================================
# 2. FULL-SCALE 4-PANEL BENCHMARK CHART (1600 x 880)
# =========================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 8.2), dpi=150)
fig.patch.set_facecolor("#0E1117")
fig.suptitle(
    "Qwen4-35B-A3B-KoCocoa-rsLoRA — Full-Scale 5-Way Benchmark (3,480 Runs · RTX 5090 · kr_pure=off · eval_overlap=0)",
    color="#F8FAFC", fontsize=15.5, fontweight="bold", y=0.965
)

labels = ["Base Stock\n(Q6_K)", "LPFchan\n(17.7 MB)", "LangLock-KO\n(30.6 MB)", "LPF + LangLock\n(48.3 MB)", "KoCocoa v1\nSolo (33.1 MB)"]
colors_std = ["#64748B", "#60A5FA", "#A78BFA", "#F59E0B", "#10B981"]

def style_ax(ax, title, subtitle=""):
    ax.set_facecolor("#151A23")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#2B3445")
    ax.tick_params(colors="#CBD5E1", labelsize=9.8)
    ax.grid(axis="y", color="#232B3A", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, color="#F8FAFC", fontsize=12.0, fontweight="bold", pad=22, loc="left")
    if subtitle:
        ax.text(0.0, 1.022, subtitle, transform=ax.transAxes, color="#94A3B8", fontsize=9.2, ha="left", va="bottom")

x = np.arange(len(labels))

# Panel 1: Full KoMT-Bench (n=80) Leak Rate (LOWER IS BETTER!)
ax = axes[0, 0]
style_ax(ax, "1. Full KoMT-Bench Foreign Leakage Rate (Lower is Better ↓)", "n = 80 prompts (100% complete)")
leaks = [48.8, 8.8, 6.2, 3.8, 1.2]
f10k  = [40.32, 14.99, 2.82, 2.06, 0.70]
cols1 = ["#EF4444", "#F59E0B", "#A78BFA", "#FBBF24", "#10B981"]
bars = ax.bar(x, leaks, width=0.58, color=cols1, edgecolor="none", zorder=3)
ax.set_ylim(0, 60)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Leaked Responses (%)", color="#CBD5E1", fontsize=10)
for b, v, fk in zip(bars, leaks, f10k):
    ax.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%\n({fk:.2f}/10k)", ha="center", va="bottom", color="#F8FAFC", fontsize=9.2, fontweight="bold")

# Panel 2: Belebele Korean OOD (n=300)
ax = axes[0, 1]
style_ax(ax, "2. Belebele Korean Reading Comprehension (Pure OOD ↑)", "n = 300 items (0 train overlap)")
bb = [81.00, 81.67, 91.00, 90.67, 92.00]
bars = ax.bar(x, bb, width=0.58, color=colors_std, edgecolor="none", zorder=3)
ax.set_ylim(74, 97.5)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Accuracy (%)", color="#CBD5E1", fontsize=10)
for b, v in zip(bars, bb):
    cnt = int(round(v * 3))
    ax.text(b.get_x() + b.get_width()/2, v + 0.45, f"{v:.2f}%\n({cnt}/300)", ha="center", va="bottom", color="#F8FAFC", fontsize=9.2, fontweight="bold")

# Panel 3: KorQuAD 1.0 dev (n=300) EM & F1
ax = axes[1, 0]
style_ax(ax, "3. KorQuAD 1.0 dev — Span Extraction EM & F1 (↑)", "n = 300 dev items (0 dev overlap)")
em = [61.67, 61.67, 60.33, 55.33, 84.00]
f1 = [81.83, 81.82, 79.54, 76.66, 93.70]
w = 0.34
b1 = ax.bar(x - w/2, em, width=w, color=["#64748B","#64748B","#64748B","#64748B","#10B981"], label="Exact Match (EM)", zorder=3)
b2 = ax.bar(x + w/2, f1, width=w, color=["#475569","#475569","#475569","#475569","#34D399"], alpha=0.88, label="Char F1", zorder=3)
ax.set_ylim(40, 106)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Score (%)", color="#CBD5E1", fontsize=10)
ax.legend(loc="upper left", frameon=False, labelcolor="#CBD5E1", fontsize=9.5)
for b, v in zip(b1, em):
    ax.text(b.get_x() + b.get_width()/2, v + 1.1, f"{v:.1f}", ha="center", va="bottom", color="#E2E8F0", fontsize=8.8, fontweight="bold")
for b, v in zip(b2, f1):
    ax.text(b.get_x() + b.get_width()/2, v + 1.1, f"{v:.1f}", ha="center", va="bottom", color="#E2E8F0", fontsize=8.8, fontweight="bold")

# Panel 4: Capability Preservation Heatmap / Grouped Matrix (Reasoning, Coding, ToolCall, Refusal-Neutral, KoMT Clean)
ax = axes[1, 1]
style_ax(ax, "4. Multi-Capability Preservation Scoreboard (%)", "All 5 core capabilities intact")
metrics_names = ["Reasoning\n(low/hi/xhi)", "Python\nCoding", "Parallel\nToolCall", "Refusal\nNeutral", "KoMT\nClean"]
mat = np.array([
    [100.0, 100.0, 100.0,  50.0, 51.2],  # Base
    [100.0, 100.0, 100.0, 100.0, 91.2],  # LPFchan
    [100.0, 100.0, 100.0, 100.0, 93.8],  # LangLock-KO
    [100.0,  66.7, 100.0, 100.0, 96.2],  # Both
    [100.0, 100.0, 100.0, 100.0, 98.8],  # KoCocoa v1 Solo
])
ax.grid(False)
im = ax.imshow(mat, cmap="YlGn", vmin=45, vmax=102, aspect="auto")
ax.set_xticks(np.arange(len(metrics_names))); ax.set_xticklabels(metrics_names, fontsize=9.5, color="#CBD5E1")
ax.set_yticks(np.arange(len(labels))); ax.set_yticklabels(["Base Stock", "LPFchan", "LangLock-KO", "LPF+LangLock", "KoCocoa v1 ★"], fontsize=10, color="#F8FAFC")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat[i, j]
        txt_col = "#F8FAFC" if val >= 82 else "#0B1220"
        ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=10, fontweight="bold")
# Highlight bottom row (KoCocoa v1)
rect = patches.Rectangle((-0.49, 3.51), 4.98, 0.98, linewidth=2.4, edgecolor="#F3A962", facecolor="none")
ax.add_patch(rect)

plt.tight_layout(rect=[0.01, 0.025, 0.99, 0.93], h_pad=2.4, w_pad=1.8)
fig.text(0.5, 0.008, "darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA  ·  Base: dealignai-Qwen4-35B-A3B-Q6_K (kr_pure=off)  ·  190 Dense + lm_head (33.05 MB GGUF F16)", color="#94A3B8", fontsize=9.5, ha="center")
fig.savefig(out_dir / "benchmark_chart.png", dpi=150, facecolor="#0E1117")
plt.close(fig)

print("GENERATED_ASSETS_OK:", list(p.name for p in sorted(out_dir.glob("*.png"))))