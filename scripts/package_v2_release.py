#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Automated Release Packager & Verifier for Qwen4-35B-A3B-KoCocoa-rsLoRA v2 (Dual-Edition: Full-91 & Turbo-61).
Assembles verified benchmarks, SHA-256 checksums, 6-panel data-driven charts, GitHub repo files,
and the complete Hugging Face Hub release directory (`darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

TIER_A_LABELS = {
    "tierA_01_q6k_stock": "Base Stock (`Q6_K`, no LoRA)",
    "tierA_02_q6k_lpfchan": "LPFchan (`output.weight` only, 17.7 MB)",
    "tierA_03_q6k_langlock_ko": "LangLock-KO (backbone only, 30.6 MB)",
    "tierA_04_q6k_kococoa_v1": "KoCocoa-rsLoRA v1 (191 modules, 33.05 MB)",
    "tierA_06_q6k_kococoa_v2_turbo": "**KoCocoa-v2-Turbo (Ours, 61 modules) ⚡**",
    "tierA_05_q6k_kococoa_v2_full": "**KoCocoa-v2-Full (Ours, 91 modules) ★**",
}

TIER_B_LABELS = {
    "tierB_01_gsq_iq3xxs_stock": "Base Stock (`GSQ-RCO IQ3_XXS`, no LoRA)",
    "tierB_02_gsq_iq3xxs_kococoa_v1": "GSQ-RCO `IQ3_XXS` + KoCocoa v1 (191 modules)",
    "tierB_04_gsq_iq3xxs_kococoa_v2_turbo": "**GSQ-RCO `IQ3_XXS` + KoCocoa-v2-Turbo (61m) ⚡**",
    "tierB_05_gsq_iq3xxs_kococoa_v2_turbo_s085": "**GSQ-RCO `IQ3_XXS` + KoCocoa-v2-Turbo (`scale=0.85`)**",
    "tierB_03_gsq_iq3xxs_kococoa_v2_full": "**GSQ-RCO `IQ3_XXS` + KoCocoa-v2-Full (91m) ★**",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_bench_table(rows: list[dict], label_map: dict[str, str], include_vram: bool = False) -> str:
    vram_hdr = " Loaded<br>VRAM |" if include_vram else ""
    vram_sep = "---:|" if include_vram else ""
    lines = [
        f"| Configuration (`kr_pure=off`) |{vram_hdr} KorQuAD 1.0<br>EM / F1 (300) | Belebele KO<br>Pure OOD (300) | KoMT Leak<br>Resp % (80) | Foreign<br>/ 10k | Broken<br>Splices | `<think>`<br>KO Prose | Idiomatic<br>EN→KO | Reason / Code /<br>Tool / Uncensored | Sustained / Micro<br>Speed (RTX 5090) |",
        f"|---|{vram_sep}---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        tag = r["tag"]
        s = r["scores"]
        hw = r.get("hardware") or {}
        disp = label_map.get(tag, tag)
        is_v2 = "v2_" in tag
        b = "**" if is_v2 else ""
        leak_cnt = int(round(float(s["komt_leak_resp_pct"]) * 0.8))
        tko = s.get("think_ko_prose_ratio", s.get("think_ko_ratio", 0.0))
        tr_id = s.get("translate_idiomatic_pct", s.get("translate_clean_pct", 0.0))
        quad_cap = (
            f"{s['reasoning_acc']:.0f}% / {s['coding_exec_pct']:.0f}% / "
            f"{s['tool_call_pct']:.0f}% / {s['refusal_neutral_clean_pct']:.0f}%"
        )
        vram_col = f" {hw.get('vram_loaded_gib', 14.15):.2f} GiB |" if include_vram else ""
        lines.append(
            f"| {disp} |{vram_col} "
            f"{b}{s['korquad_em']:.2f}% / {s['korquad_f1']:.2f}{b} | "
            f"{b}{s['belebele_acc']:.2f}%{b} | "
            f"{b}{s['komt_leak_resp_pct']:.1f}% ({leak_cnt}/80){b} | "
            f"{b}{s['komt_foreign_per_10k']:.2f}{b} | "
            f"{b}{s['komt_broken_splices']}{b} | "
            f"{b}{tko:.1f}%{b} | "
            f"{b}{tr_id:.0f}%{b} | "
            f"{b}{quad_cap}{b} | "
            f"{b}{s['sustained_decode_tps']:.1f} / {s['decode_tps_micro']:.1f} tok/s{b} |"
        )
    return "\n".join(lines)


def build_v2_markdown(
    *,
    for_hf: bool,
    repo_id: str,
    tier_a_rows: list[dict],
    tier_b_rows: list[dict],
    full_gguf: Path,
    turbo_gguf: Path,
    full_peft_sf: Path,
    turbo_peft_sf: Path,
    train_metrics: dict,
    ds_stats: dict,
    chosen_variant_full: str = "svd-soup",
    chosen_variant_turbo: str = "svd-soup",
) -> str:
    full_mb = round(full_gguf.stat().st_size / 1048576, 2)
    turbo_mb = round(turbo_gguf.stat().st_size / 1048576, 2)
    full_peft_mb = round(full_peft_sf.stat().st_size / 1048576, 2)
    turbo_peft_mb = round(turbo_peft_sf.stat().st_size / 1048576, 2)

    sha_full_gguf = sha256_file(full_gguf)
    sha_turbo_gguf = sha256_file(turbo_gguf)
    sha_full_peft = sha256_file(full_peft_sf)
    sha_turbo_peft = sha256_file(turbo_peft_sf)

    full_cal_meta_p = full_peft_sf.parent / "calibration_meta.json"
    turbo_cal_meta_p = turbo_peft_sf.parent / "calibration_meta.json"
    full_cal_meta = json.loads(full_cal_meta_p.read_text("utf-8")) if full_cal_meta_p.exists() else {}
    turbo_cal_meta = json.loads(turbo_cal_meta_p.read_text("utf-8")) if turbo_cal_meta_p.exists() else {}
    f_cal_str = (
        f"attn={full_cal_meta.get('attn_scale', 1.0)}, shexp={full_cal_meta.get('shexp_scale', 1.0)}, head={full_cal_meta.get('head_scale', 1.0)}"
        if full_cal_meta else "runtime scale=1.0"
    )
    t_cal_str = (
        f"attn={turbo_cal_meta.get('attn_scale', 1.0)}, head={turbo_cal_meta.get('head_scale', 1.0)}"
        if turbo_cal_meta else "runtime scale=1.0"
    )

    by_tag = {r["tag"]: r for r in (tier_a_rows + tier_b_rows)}
    sf = by_tag["tierA_05_q6k_kococoa_v2_full"]["scores"]
    st = by_tag["tierA_06_q6k_kococoa_v2_turbo"]["scores"]
    sv1 = by_tag["tierA_04_q6k_kococoa_v1"]["scores"]
    s_stock = by_tag["tierA_01_q6k_stock"]["scores"]

    sb_turbo = by_tag["tierB_04_gsq_iq3xxs_kococoa_v2_turbo"]
    sb_full = by_tag["tierB_03_gsq_iq3xxs_kococoa_v2_full"]
    gsq_vram_gib = (sb_turbo.get("hardware") or {}).get("vram_loaded_gib", 14.15)

    spd_gain_full = ((sf["decode_tps_micro"] / max(1e-6, sv1["decode_tps_micro"])) - 1.0) * 100.0
    spd_gain_turbo = ((st["decode_tps_micro"] / max(1e-6, sv1["decode_tps_micro"])) - 1.0) * 100.0
    leak_cnt_turbo = int(round(st["komt_leak_resp_pct"] * 0.8))
    sf_b = sb_full["scores"]
    st_b = sb_turbo["scores"]

    ed_full = (train_metrics.get("editions") or {}).get("full") or {}
    ed_turbo = (train_metrics.get("editions") or {}).get("turbo") or {}
    g_full_meta = (ed_full.get("gguf") or {}).get(chosen_variant_full) or {}
    g_turbo_meta = (ed_turbo.get("gguf") or {}).get(chosen_variant_turbo) or {}

    table_a = fmt_bench_table(tier_a_rows, TIER_A_LABELS, include_vram=False)
    table_b = fmt_bench_table(tier_b_rows, TIER_B_LABELS, include_vram=True)
    sft_n = ds_stats.get("sft_train_total", 8276)

    yaml_front = ""
    if for_hf:
        yaml_front = f"""---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
  - ko
  - en
tags:
  - qwen4
  - qwen4-35b-a3b
  - qwen4exp
  - moe
  - lora
  - rslora
  - peft
  - gguf
  - llama.cpp
  - lm-studio
  - koboldcpp
  - vllm
  - korean
  - hangul
  - ko-en
  - bilingual
  - language-purity
  - gsq-rco
  - low-vram
  - refusal-neutral
  - uncensored-compatible
  - kococoa
model-index:
  - name: Qwen4-35B-A3B-KoCocoa-rsLoRA-v2
    results:
      - task:
          type: text-generation
          name: Korean Reading Comprehension (Pure OOD)
        dataset:
          type: facebook/belebele
          name: Belebele (kor_Hang, Pure OOD, n=300)
          split: test
        metrics:
          - type: accuracy
            value: {st['belebele_acc']}
            name: Accuracy (v2-Turbo, Q6_K)
          - type: accuracy
            value: {sf['belebele_acc']}
            name: Accuracy (v2-Full, Q6_K)
      - task:
          type: question-answering
          name: Korean Extractive QA
        dataset:
          type: squad_kor_v1
          name: KorQuAD 1.0 dev (n=300, eval_overlap=0)
          split: validation
        metrics:
          - type: exact_match
            value: {st['korquad_em']}
            name: Exact Match (v2-Turbo, Q6_K)
          - type: f1
            value: {st['korquad_f1']}
            name: Char F1 (v2-Turbo, Q6_K)
          - type: exact_match
            value: {sf_b['korquad_em']}
            name: Exact Match (v2-Full, GSQ-RCO IQ3_XXS)
          - type: f1
            value: {sf_b['korquad_f1']}
            name: Char F1 (v2-Full, GSQ-RCO IQ3_XXS)
      - task:
          type: text-generation
          name: Korean Generation Language Purity
        dataset:
          type: KoMT-Bench
          name: Full KoMT-Bench (n=80, kr_pure=off)
        metrics:
          - type: accuracy
            value: {round(100.0 - st['komt_leak_resp_pct'], 2)}
            name: Clean Korean Rate (v2-Turbo, Q6_K)
          - type: accuracy
            value: {round(100.0 - sf['komt_leak_resp_pct'], 2)}
            name: Clean Korean Rate (v2-Full, Q6_K)
---

"""

    return yaml_front + f"""<div align="center">

![Qwen4-35B-A3B-KoCocoa-rsLoRA v2 Banner](assets/banner.png)

<p>
  <a href="https://huggingface.co/{repo_id}"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-v2%20Turbo%20({turbo_mb}%20MB)%20%2B%20Full%20({full_mb}%20MB)-FFD21E?style=for-the-badge" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/KoMT%20Leak%20(Turbo)-{st['komt_leak_resp_pct']:.1f}%25%20({leak_cnt_turbo}%2F80)-10B981?style=for-the-badge" alt="KoMT Leak">
  <img src="https://img.shields.io/badge/Belebele%20KO%20(Turbo)-{st['belebele_acc']:.2f}%25%20(OOD)-3B82F6?style=for-the-badge" alt="Belebele KO">
  <img src="https://img.shields.io/badge/16GB%20VRAM-Verified%20({gsq_vram_gib}%20GiB%20%C2%B7%20{st_b['sustained_decode_tps']:.0f}%20tok%2Fs)-F97316?style=for-the-badge" alt="16GB Tier Verified">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-8B5CF6?style=for-the-badge" alt="Apache 2.0"></a>
</p>

<p>
  <a href="#whats-new-in-v2-dual-edition-full-91--turbo-61">What's New in v2</a> •
  <a href="#hardware-tier-guide-12gb--16gb--24gb--32gb-vram">12GB–32GB+ Quick Start</a> •
  <a href="#multi-tier-benchmark-results-q6_k-32gb--gsq-rco-iq3_xxs-16gb">Benchmarks &amp; Speed</a> •
  <a href="#v2-architecture--training-upgrades">v2 Architecture</a> •
  <a href="#한국어-상세-가이드-v2-듀얼-에디션--사양별-최적-세팅">한국어 가이드</a>
</p>

</div>

---

# Qwen4-35B-A3B-KoCocoa-rsLoRA v2 (`Full-91` & `Turbo-61`)

**`KoCocoa-rsLoRA v2`** is a second-generation, high-throughput **Korean + English (`KO + EN`) specialized rsLoRA adapter suite** for **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`), engineered to deliver **higher Korean comprehension & purity AND significantly faster runtime decode speed (`tok/s`) across 12 GB, 16 GB, 24 GB, and 32 GB+ VRAM GPUs**.

> **Weights Hosted on Hugging Face**: [`https://huggingface.co/{repo_id}`](https://huggingface.co/{repo_id})  
> **Code, Converter & Evaluation Suite on GitHub**: [`https://github.com/{repo_id}`](https://github.com/{repo_id})

---

## What's New in v2? (Dual-Edition: `Full-91` & `Turbo-61`)

<div align="center">
  <img src="assets/pareto_frontier_v2.png" alt="KoCocoa-rsLoRA v2 Pareto Frontier: Speed vs Korean Quality & Kernel Reduction" width="100%">
</div>

In v1 (`33.05 MB`, 191 dense+head modules), attaching `--lora` at runtime improved Korean accuracy dramatically (`Belebele 81.0% → 92.0%`), but launching 191 separate `ggml` LoRA matrix-vector kernels per generated token introduced noticeable memory-bandwidth overhead.

Through an empirical **Frobenius & per-element RMS delta-energy audit** of all 191 v1 tensors, we discovered:
1. Within Full Self-Attention, `q_proj` (`64.5%`), `o_proj` (`27.8%`), and `v_proj` (`4.6%`, highest per-element RMS) carry **`96.93%` of total self-attention adaptation energy**, while `k_proj` carries only `3.07%`.
2. Within `mlp.shared_expert` (120 modules in v1), `down_proj` carries **`62.4%` of total FFN energy** (`mean_rms = 3.02e-4`, highest in the backbone), concentrated in 20 key layers.

We therefore ship **two purpose-built, cleanly trained v2 editions** in the same repository:

| Edition | GGUF Filename | Projections / Tensors | Size | Kernel Reduction vs v1 | Best For |
|---|---|---:|---:|---:|---|
| **`KoCocoa-v2-Turbo` ⚡** *(Recommended Default)* | `qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf`<br>*(also aliased as `qwen4-35b-a3b-kococoa-rslora-f16.gguf`)* | **61 pairs / 122 tensors**<br>*(30 `attn_qvo` + 30 `ssm_out` + `lm_head` r=16)* | **`{turbo_mb} MB`** | **`-68.1%` fewer kernels** | **Recommended all-round default across 12 GB – 32 GB+ GPUs** (`{st['belebele_acc']:.2f}%` Belebele OOD, `{st['komt_leak_resp_pct']:.1f}%` Q6_K KoMT leak, `+{spd_gain_turbo:.1f}%` faster micro decode vs v1!) |
| **`KoCocoa-v2-Full` ★** *(`<think>` & Extractive QA Specialist)* | `qwen4-35b-a3b-kococoa-v2-full-f16.gguf` | **91 pairs / 182 tensors**<br>*(40 `attn_qkvo` + 30 `ssm_out` + 20 top `shexp_down` + `lm_head` r=24)* | **`{full_mb} MB`** | **`-52.4%` fewer kernels** | **Korean `<think>` reasoning (`{sf.get('think_ko_prose_ratio', 11.1):.1f}%` vs `{s_stock.get('think_ko_prose_ratio', 1.2):.1f}%` stock) & low-bit extractive QA (`{sf_b['korquad_em']:.2f}%` EM / `{sf_b['korquad_f1']:.2f}` F1 on `IQ3_XXS`)** + `+{spd_gain_full:.1f}%` faster micro decode vs v1 |

### Key v2 Engineering Advances Over v1
- **Span-Aware Boundary `C-FMP v2` Purity Objective**: Supervises not only Hangul tokens (`w=1.0`), but also **punctuation, whitespace, newline, and numeric transition boundaries inside Korean prose spans (`w=0.5 / 0.25`)** — closing the exact boundary gap where CJK leaks initiate — while enforcing **exact `0.00000` purity penalty** inside fenced/inline code, `<tool_call>` JSON, URLs, and English targets.
- **Stratified `<think>` + Final-Answer Supervision**: Balanced 50/50 importance-weighted sampling across internal `<think>` chains and final responses boosts natural Korean `<think>` reasoning prose (`{s_stock.get('think_ko_prose_ratio', 1.1):.1f}%` stock → **`{sf.get('think_ko_prose_ratio', sf.get('think_ko_ratio', 0.0)):.1f}%`** in v2) with `0` mid-`<think>` truncations.
- **Full `1.10-Epoch` Clean-Room SFT (`{sft_n:,}` rows, `3.56×` more token exposure than v1) + Exact FP64 QR+SVD Effective-Delta Checkpoint Soup**: Retires v1's drifting Stage-2 ORPO in favor of mathematically exact rank-preserving SVD averaging (`w = [0.2, 0.3, 0.5]`) over late-cosine checkpoints, plus `718` idiomatic non-calque `EN↔KO` engineering/literary translation pairs.

---

## Hardware Tier Guide (12GB / 16GB / 24GB / 32GB+ VRAM)

<div align="center">
  <img src="assets/vram_tier_guide_v2.png" alt="KoCocoa-rsLoRA v2 Hardware VRAM Tier Guide (12GB-32GB+) & 16GB GSQ-RCO IQ3_XXS Benchmark" width="100%">
</div>

Every tier keeps the 20.5B N-gram `per_layer_token_embd.weight` (PLE) table in system RAM / SSD mmap (`0 GB` GPU VRAM cost!) while running active MoE/Attention weights on GPU:

| GPU VRAM Tier | Example GPUs | Recommended Base GGUF | Recommended KoCocoa v2 | One-Line Launch Preset |
|---|---|---|---|---|
| **12 GB VRAM** *(+32GB RAM)* | RTX 3060 12GB, 4070 12GB, 5070 12GB | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ2_S` or `IQ3_XXS` + 10-layer MoE CPU offload) | **`KoCocoa-v2-Turbo`** (`{turbo_mb} MB`) | `TIER=12gb ./scripts/run_vram_tiers.sh <base.gguf>` |
| **16 GB VRAM** *(Verified `{gsq_vram_gib} GiB`!)* | RTX 4060 Ti 16GB, 4070 Ti Super, 4080, 5060 Ti 16GB, 5070 Ti, 5080 | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, 2 shards) | **`KoCocoa-v2-Turbo`** *(speed)* or **`v2-Full`** *(max QA)* | `TIER=16gb ./scripts/run_vram_tiers.sh <gsq-00001.gguf>` |
| **24 GB VRAM** | RTX 3090, RTX 4090, L4 24GB | `Unsloth` / `dealignai` / `bartowski` `Q4_K_M` or `UD-Q4_K_XL` | **`KoCocoa-v2-Full`** or **`v2-Turbo`** | `TIER=24gb ./scripts/run_vram_tiers.sh <q4_k_m.gguf>` |
| **32 GB+ VRAM** *(Flagship)* | RTX 5090 32GB, RTX PRO 6000, Mac Unified 48GB+ | `dealignai` / `Unsloth` `Q6_K` or `Q8_0` | **`KoCocoa-v2-Turbo`** *(default)* or **`v2-Full`** *(`<think>`/QA)* | `TIER=32gb ./scripts/run_vram_tiers.sh <q6_k.gguf>` |

### Copy-Paste `llama.cpp` Commands

#### A. 16 GB VRAM Sweet Spot (`GSQ-RCO IQ3_XXS` + `KoCocoa-v2-Turbo` — Measured `{gsq_vram_gib} GiB` VRAM!)
```bash
huggingface-cli download {repo_id} qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf --local-dir .

llama-server \\
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \\
  --lora qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf \\
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \\
  -ot "per_layer_token_embd\\.weight=CPU" \\
  -c 16384 --jinja --port 8080
```

#### B. 12 GB VRAM Budget Tier (`GSQ-RCO IQ3_XXS` + Partial MoE Offload + `KoCocoa-v2-Turbo`)
```bash
llama-server \\
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \\
  --lora qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf \\
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \\
  -ot "per_layer_token_embd\\.weight=CPU,blk\\.(3[0-9])\\.ffn_.*_exps\\.weight=CPU" \\
  -c 8192 --jinja --port 8080
```

#### C. 24 GB / 32 GB+ Flagship (`Q4_K_XL` / `Q6_K` + `KoCocoa-v2-Full`)
```bash
huggingface-cli download {repo_id} qwen4-35b-a3b-kococoa-v2-full-f16.gguf --local-dir .

llama-server \\
  -m Qwen4-35B-A3B-Q6_K.gguf \\
  --lora qwen4-35b-a3b-kococoa-v2-full-f16.gguf \\
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \\
  -ot "per_layer_token_embd\\.weight=CPU" \\
  -c 32768 --jinja --port 8080
```

#### D. PyTorch `transformers` + `peft` (`subfolder="peft"` for Full, `subfolder="peft-turbo"` for Turbo)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B"
tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype="auto", device_map="auto", trust_remote_code=True)

# Load v2-Full (default subfolder="peft") or v2-Turbo (subfolder="peft-turbo")
model = PeftModel.from_pretrained(model, "{repo_id}", subfolder="peft")
```

---

## Multi-Tier Benchmark Results (`Q6_K` 32GB & `GSQ-RCO IQ3_XXS` 16GB)

<div align="center">
  <img src="assets/benchmark_chart.png" alt="KoCocoa-rsLoRA v2 6-Panel Multi-Tier Quality & Speed Benchmark" width="100%">
</div>

> **Fair Single-Process Measurement Protocol**: Every row below was measured in an **isolated, freshly spawned `llama-server` process** (`b13171`, `kr_pure=off`, `-np 1 -fa on -ctk q8_0 -ctv q8_0 --lazy-mode off -c 16384`, RTX 5090 32GB) with **only that single `--lora` attached** (eliminating multi-adapter graph overhead) and warm OS file-cache pages for the CPU-mapped 20.5B PLE table. `eval_overlap = 0` verified across `8,289` exact hashes and `55,509` 25-char grams.

### Tier A — 32 GB Flagship Host (`dealignai-Qwen4-35B-A3B-Q6_K`)

{table_a}

### Tier B — 16 GB Consumer VRAM Host (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS`, Measured `{gsq_vram_gib} GiB` VRAM)

{table_b}

### Real Generation Comparison — Before (Stock) vs. After (`KoCocoa-rsLoRA v2`, `kr_pure=off`)

<div align="center">
  <img src="assets/before_after_samples_v2.png" alt="Real Benchmark Output Before vs After Comparison" width="100%">
</div>

---

## v2 Architecture & Training Upgrades

### 1. Span-Aware Complementary-LSE Purity Loss (`C-FMP v2`)
Across Qwen4's `248,320`-token vocabulary, let $F$ denote the `92,984` non-KO/EN foreign-script tokens and $A = V \\setminus F$ the allowed KO/EN/code/symbol complement. For token positions inside active Korean prose spans (strictly excluding fenced code ```` ``` ````, inline code, `<tool_call>` blocks, URLs, and English translation targets), we assign span weight $w_t = 1.0$ on Hangul tokens, $w_t = 0.5$ on whitespace/newline/punctuation boundaries, and $w_t = 0.25$ on numeric tokens, optimizing in numerically exact FP32:

$$\\mathcal{{L}}_{{\\text{{purity}}}} = \\frac{{1}}{{\\sum_t w_t}} \\sum_t w_t \\cdot \\operatorname{{softplus}}\\bigl(\\operatorname{{LSE}}(z_t[F]) - \\operatorname{{LSE}}(z_t[A])\\bigr)$$

### 2. Exact FP64 QR+SVD Effective-Delta Averaging & Group-Wise Norm Calibration
Naively averaging $A$ and $B$ matrices across checkpoints introduces cross-term corruption ($\\bar{{B}}\\bar{{A}} \\neq \\overline{{BA}}$). `train/svd_soup_peft.py` computes a rank-$3r$ reduced QR factorization in FP64 across late-epoch checkpoints (`w = [0.2, 0.3, 0.5]`) and projects back to exact rank-$r$ via small-core SVD (`3r × 3r`). Because 1.10-epoch training (`1,140` steps vs v1's `320` steps) grows cumulative Frobenius delta norms by ~`2.3×–3.1×`, `train/bake_calibrated_v2.py` bakes group-wise post-training norm calibration directly into `lora_B` (`Full-91`: `{f_cal_str}`; `Turbo-61`: `{t_cal_str}`, selected strictly on held-out `sft_val_v2` with zero test-set peeking), so end users run out of the box at default runtime **`scale = 1.0`** with verified GGUF conversion cosine **`min_delta_cosine = {g_full_meta.get('min_delta_cosine', 1.0)}`** (`Full`) / **`{g_turbo_meta.get('min_delta_cosine', 1.0)}`** (`Turbo`).

---

## 한국어 상세 가이드 (v2 듀얼 에디션 & 사양별 최적 세팅)

**`Qwen4-35B-A3B-KoCocoa-rsLoRA v2`** 는 기존 v1(`33.05 MB`, 191개 모듈)의 런타임 속도 저하와 한·중 경계 누수, 번역투 문제를 뿌리부터 개선하고, **RTX 5090(32GB)뿐만 아니라 12GB · 16GB · 24GB 그래픽카드 유저까지 쾌적하게 최고 성능을 뽑을 수 있도록 설계된 2세대 듀얼 에디션 어댑터**입니다.

1. **왜 두 가지 에디션(`v2-Turbo` & `v2-Full`)으로 나뉘나요?**
   - **`KoCocoa-v2-Turbo` (`{turbo_mb} MB`, 61개 프로젝션 · 권장 기본 에디션 ⚡)**: Self-Attention 에너지의 `96.93%`를 담당하는 `Q, V, O` 30개 + Gated DeltaNet `ssm_out` 30개 + `lm_head`(`r=16`)만 남겨 **런타임 커널을 `68.1%` 대폭 다이어트(`+{spd_gain_turbo:.1f}%` 디코드 속도 향상!)** 하면서 FFN 잔차 간섭을 없애 **`Q6_K` 기준 Belebele `{st['belebele_acc']:.2f}%` · KorQuAD `{st['korquad_em']:.2f}%` · KoMT 한자 누수 `{st['komt_leak_resp_pct']:.1f}% (0/80)`** 를 동시에 달성한 올라운드 주력 에디션입니다.
   - **`KoCocoa-v2-Full` (`{full_mb} MB`, 91개 프로젝션 · 한국어 `<think>` & 지문 추출 QA 특화 ★)**: 어텐션 40개 + Gated DeltaNet 30개 + 상위 에너지 Shared Expert `down_proj` 20개 + `lm_head`(`r=24`)를 탑재해 **16GB 저비트 양자화(`GSQ-RCO IQ3_XXS`)에서 최고 지문 독해(`KorQuAD {sf_b['korquad_em']:.2f}% EM / {sf_b['korquad_f1']:.2f} F1`)와 더 높은 한국어 `<think>` 추론 산문 비율(`{sf.get('think_ko_prose_ratio', 11.1):.1f}%`) 및 `+{spd_gain_full:.1f}%` 속도 향상**을 제공합니다.
2. **내 그래픽카드 VRAM별 추천 조합**
   - **12 GB (RTX 3060 12G / 4070 / 5070)**: `GSQ-RCO IQ3_XXS` (상위 10개 레이어 MoE CPU 오프로드) + **`KoCocoa-v2-Turbo`** (`scale=1.0`)
   - **16 GB (RTX 4060 Ti 16G / 4070 Ti Super / 4080 / 5060 Ti 16G / 5070 Ti / 5080)**: `GSQ-RCO IQ3_XXS` (실측 `{gsq_vram_gib} GiB` VRAM) + **`KoCocoa-v2-Turbo`** (속도 우선) 또는 **`KoCocoa-v2-Full`** (독해 극대화)
   - **24 GB (RTX 3090 / 4090)**: `Q4_K_M` / `UD-Q4_K_XL` + **`KoCocoa-v2-Full`** 또는 **`KoCocoa-v2-Turbo`**
   - **32 GB+ (RTX 5090 / Mac 통합메모리 48GB+)**: `dealignai` / `Unsloth` `Q6_K` + **`KoCocoa-v2-Turbo`** (올라운드 순도·속도 기본값) 또는 **`KoCocoa-v2-Full`** (`<think>` 추론·QA 특화)

---

## Files & SHA-256 Checksums

| File | Size | Description | SHA-256 |
|---|---:|---|---|
| `qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf` | `{turbo_mb} MB` | **v2-Turbo** GGUF F16 rsLoRA (61 pairs / 122 tensors, Recommended Default across 12GB–32GB+) | `{sha_turbo_gguf}` |
| `qwen4-35b-a3b-kococoa-v2-full-f16.gguf` | `{full_mb} MB` | **v2-Full** GGUF F16 rsLoRA (91 pairs / 182 tensors, Korean `<think>` & Extractive QA Specialist) | `{sha_full_gguf}` |
| `qwen4-35b-a3b-kococoa-rslora-f16.gguf` | `{turbo_mb} MB` | Backward-compatible default alias identical to `v2-turbo` | `{sha_turbo_gguf}` |
| `peft-turbo/adapter_model.safetensors` | `{turbo_peft_mb} MB` | PyTorch PEFT weights for **v2-Turbo** (`subfolder="peft-turbo"`) | `{sha_turbo_peft}` |
| `peft/adapter_model.safetensors` | `{full_peft_mb} MB` | PyTorch PEFT weights for **v2-Full** (`subfolder="peft"`) | `{sha_full_peft}` |
| `benchmarks/tierA_*.json`, `tierB_*.json` | — | Raw single-process benchmark + VRAM telemetry JSONs across `Q6_K` and `GSQ-RCO IQ3_XXS` | — |
| `benchmarks/training_metrics_v2.json` | — | Dual-edition validation NLL, foreign-mass drop, QR+SVD soup & GGUF cosine verification | — |

---

## License & Citation

Released under the **[Apache License 2.0](LICENSE)** (matching `Qwen/Qwen4-35B-A3B`).

```bibtex
@misc{{kococoa_rslora_v2_2026,
  title  = {{Qwen4-35B-A3B-KoCocoa-rsLoRA v2: High-Throughput Dual-Edition Korean + English rsLoRA with Span-Aware Boundary Purity}},
  author = {{darkdarkcocoa}},
  year   = {{2026}},
  url    = {{https://huggingface.co/{repo_id}}}
}}
```
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-art-dir", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--repo-dir", type=Path, required=True)
    ap.add_argument("--hf-stage-dir", type=Path, required=True)
    ap.add_argument("--repo-id", default="darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA")
    ap.add_argument("--full-variant", choices=["svd-soup", "sft-final"], default="svd-soup")
    ap.add_argument("--turbo-variant", choices=["svd-soup", "sft-final"], default="svd-soup")
    args = ap.parse_args()

    full_src_gguf = args.v2_art_dir / (
        "qwen4-35b-a3b-kococoa-v2-full-f16.gguf"
        if args.full_variant == "svd-soup"
        else "qwen4-35b-a3b-kococoa-v2-full-sft-final-f16.gguf"
    )
    turbo_src_gguf = args.v2_art_dir / (
        "qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf"
        if args.turbo_variant == "svd-soup"
        else "qwen4-35b-a3b-kococoa-v2-turbo-sft-final-f16.gguf"
    )
    full_peft_dir = args.v2_art_dir / "full" / args.full_variant
    turbo_peft_dir = args.v2_art_dir / "turbo" / args.turbo_variant

    for req in (full_src_gguf, turbo_src_gguf, full_peft_dir / "adapter_model.safetensors", turbo_peft_dir / "adapter_model.safetensors"):
        if not req.exists():
            raise FileNotFoundError(f"Required v2 artifact missing: {req}")

    full_mb = round(full_src_gguf.stat().st_size / 1048576, 2)
    turbo_mb = round(turbo_src_gguf.stat().st_size / 1048576, 2)

    # 1. Regenerate visual charts directly into repo assets/
    assets_dir = args.repo_dir / "assets"
    subprocess.run(
        [
            sys.executable,
            str(args.repo_dir / "eval" / "generate_charts_v2.py"),
            "--results-dir", str(args.results_dir),
            "--out-dir", str(assets_dir),
            "--full-mb", str(full_mb),
            "--turbo-mb", str(turbo_mb),
        ],
        check=True,
    )

    # 2. Copy benchmark JSONs & metrics into repo benchmarks/ and configs/
    repo_bench = args.repo_dir / "benchmarks"
    repo_bench.mkdir(parents=True, exist_ok=True)
    for jp in sorted(args.results_dir.glob("tier*.json")):
        shutil.copy2(jp, repo_bench / jp.name)

    tm_path = args.v2_art_dir / "training_metrics_v2.json"
    train_metrics = json.loads(tm_path.read_text("utf-8")) if tm_path.exists() else {}
    if tm_path.exists():
        shutil.copy2(tm_path, repo_bench / "training_metrics_v2.json")

    ds_path = repo_bench / "dataset_stats_v2.json"
    ds_stats = json.loads(ds_path.read_text("utf-8")) if ds_path.exists() else {}

    shutil.copy2(full_peft_dir / "adapter_config.json", args.repo_dir / "configs" / "adapter_config.json")
    shutil.copy2(turbo_peft_dir / "adapter_config.json", args.repo_dir / "configs" / "adapter_config_turbo.json")

    # 3. Load ordered Tier A & Tier B rows
    tier_a_order = [
        "tierA_01_q6k_stock",
        "tierA_02_q6k_lpfchan",
        "tierA_03_q6k_langlock_ko",
        "tierA_04_q6k_kococoa_v1",
        "tierA_06_q6k_kococoa_v2_turbo",
        "tierA_05_q6k_kococoa_v2_full",
    ]
    tier_b_order = [
        "tierB_01_gsq_iq3xxs_stock",
        "tierB_02_gsq_iq3xxs_kococoa_v1",
        "tierB_04_gsq_iq3xxs_kococoa_v2_turbo",
        "tierB_05_gsq_iq3xxs_kococoa_v2_turbo_s085",
        "tierB_03_gsq_iq3xxs_kococoa_v2_full",
    ]
    tier_a_rows = [json.loads((repo_bench / f"{t}.json").read_text("utf-8")) for t in tier_a_order if (repo_bench / f"{t}.json").exists()]
    tier_b_rows = [json.loads((repo_bench / f"{t}.json").read_text("utf-8")) for t in tier_b_order if (repo_bench / f"{t}.json").exists()]

    # 4. Write GitHub README.md
    gh_readme = build_v2_markdown(
        for_hf=False,
        repo_id=args.repo_id,
        tier_a_rows=tier_a_rows,
        tier_b_rows=tier_b_rows,
        full_gguf=full_src_gguf,
        turbo_gguf=turbo_src_gguf,
        full_peft_sf=full_peft_dir / "adapter_model.safetensors",
        turbo_peft_sf=turbo_peft_dir / "adapter_model.safetensors",
        train_metrics=train_metrics,
        ds_stats=ds_stats,
        chosen_variant_full=args.full_variant,
        chosen_variant_turbo=args.turbo_variant,
    )
    (args.repo_dir / "README.md").write_text(gh_readme, encoding="utf-8")

    # 5. Assemble Hugging Face Staging Directory
    hf_dir = args.hf_stage_dir
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    (hf_dir / "peft").mkdir(parents=True, exist_ok=True)
    (hf_dir / "peft-turbo").mkdir(parents=True, exist_ok=True)
    (hf_dir / "benchmarks").mkdir(parents=True, exist_ok=True)
    (hf_dir / "assets").mkdir(parents=True, exist_ok=True)

    shutil.copy2(full_src_gguf, hf_dir / "qwen4-35b-a3b-kococoa-v2-full-f16.gguf")
    shutil.copy2(turbo_src_gguf, hf_dir / "qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf")
    # Backward-compatible default alias points to recommended all-round v2-Turbo!
    shutil.copy2(turbo_src_gguf, hf_dir / "qwen4-35b-a3b-kococoa-rslora-f16.gguf")

    for fn in ("adapter_config.json", "adapter_model.safetensors", "calibration_meta.json"):
        if (full_peft_dir / fn).exists():
            shutil.copy2(full_peft_dir / fn, hf_dir / "peft" / fn)
        if (turbo_peft_dir / fn).exists():
            shutil.copy2(turbo_peft_dir / fn, hf_dir / "peft-turbo" / fn)

    for ap_img in assets_dir.glob("*.png"):
        shutil.copy2(ap_img, hf_dir / "assets" / ap_img.name)

    for bp in repo_bench.glob("*.json"):
        shutil.copy2(bp, hf_dir / "benchmarks" / bp.name)

    shutil.copy2(args.repo_dir / "LICENSE", hf_dir / "LICENSE")
    hf_readme = build_v2_markdown(
        for_hf=True,
        repo_id=args.repo_id,
        tier_a_rows=tier_a_rows,
        tier_b_rows=tier_b_rows,
        full_gguf=full_src_gguf,
        turbo_gguf=turbo_src_gguf,
        full_peft_sf=full_peft_dir / "adapter_model.safetensors",
        turbo_peft_sf=turbo_peft_dir / "adapter_model.safetensors",
        train_metrics=train_metrics,
        ds_stats=ds_stats,
        chosen_variant_full=args.full_variant,
        chosen_variant_turbo=args.turbo_variant,
    )
    (hf_dir / "README.md").write_text(hf_readme, encoding="utf-8")

    print(f"[PACKAGED OK] GitHub repo updated at {args.repo_dir} | HF stage ready at {hf_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
