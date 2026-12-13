<div align="center">

![Qwen4-35B-A3B-KoCocoa-rsLoRA Banner](assets/banner.png)

<p>
  <a href="https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Download%20Weights%20(33.05%20MB)-FFD21E?style=for-the-badge" alt="Hugging Face Model"></a>
  <a href="https://huggingface.co/collections/darkdarkcocoa/qwen4-35b-a3b-korean-english-local-stack-kococoa-rslora"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Collection-Compatible%20GGUF%20Stack-F97316?style=for-the-badge" alt="HF Collection"></a>
  <img src="https://img.shields.io/badge/KoMT%20Leak-1.2%25%20(1%2F80)-10B981?style=for-the-badge" alt="KoMT Leak">
  <img src="https://img.shields.io/badge/Belebele%20KO-92.0%25%20(+11.0%25p)-3B82F6?style=for-the-badge" alt="Belebele KO">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-8B5CF6?style=for-the-badge" alt="Apache 2.0"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> •
  <a href="#full-scale-3480-run-benchmarks">3,480-Run Benchmarks</a> •
  <a href="#before--after--compatible-models">Before / After</a> •
  <a href="#reproducing-the-pipeline">Training &amp; GGUF Converter</a> •
  <a href="#한국어-요약-가이드">한국어 가이드</a>
</p>

</div>

# Qwen4-35B-A3B-KoCocoa-rsLoRA

Official training, bit-exact `qwen4exp` GGUF conversion, clean-room dataset curation, and 3,480-run evaluation codebase for **`darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA`** — a drop-in, standalone **33.05 MB** Korean + English (`KO + EN`) specialized rsLoRA adapter for **`Qwen/Qwen4-35B-A3B`**.

> **Model Weights (GGUF F16 `33.05 MB` + PyTorch PEFT `66.10 MB`)** are hosted on Hugging Face:  
> 👉 **[`https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA`](https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA)**

---

## Key Highlights

- **Single `33.05 MB` File Seals Non-KO/EN Leakage (`48.8% → 1.2%`, `0` Broken Splices)**:  
  Eliminates stray Chinese Hanzi (`再无别无二`), Japanese Kana, Cyrillic, Arabic, and broken mid-word English splices (`come라던`, `eventual에`) on full 80-prompt **KoMT-Bench (`kr_pure=off`)** — **3× cleaner** than even stacking 2 adapters (`LPFchan + LangLock-KO`, `3.8%` / `2.06/10k`) with **zero companion LoRA needed**.
- **Genuine Pure-OOD Korean Comprehension Jump (`+11.0%p` Belebele, `+22.3%p` KorQuAD EM)**:  
  Lifts **Belebele KO (`n=300`, 0 train overlap)** from `81.00% → 92.00%` (`276/300`) and **KorQuAD 1.0 dev (`n=300`, 0 dev overlap)** from `61.67% → 84.00% EM / 93.70 F1`.
- **100% Preservation of Reasoning, Coding, Tool Calling & Uncensored Behavior**:  
  Leaves all **256 routed MoE experts untouched** and applies purity loss strictly at Hangul target positions (`0.00000` gradient on English/code/JSON). Keeps **`100%`** on Reasoning (`low/high/xhigh`), live-executed Python Coding, Parallel `<tool_call>`, EN→KO Translation, and Refusal-Neutral compatibility.
- **Bit-Exact `qwen4exp` GGUF LoRA Converter Included (`convert/convert_qwen4_lora_to_gguf.py`)**:  
  Solves upstream `llama.cpp` Qwen4 LoRA gaps (shared-input block-diagonal fusion for `attn_qkv_gate` & `ssm_beta_alpha`, Gated DeltaNet V-head permutation on 30 `ssm_out` layers, top-level `lm_head` → `output.weight`, and exact `rsLoRA` $\alpha/\sqrt{r}$ + asymmetric `rank_pattern` scaling) with verified `min_delta_cosine = 0.9999999`.
- **191/191 Compatible with `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`~14 GB` VRAM)**:  
  Works out of the box on 16 GB GPUs (`--ple --lora`) as well as Unsloth, `dealignai`, `Heretic`, `ggml-org`, `bartowski`, and official BF16/FP8 checkpoints.

---

## Repository Structure

| Path | Description |
|---|---|
| [`data/build_sft_dataset.py`](data/build_sft_dataset.py) | Clean-room open-license Korean SFT + isolated Eval builder (`eval_overlap = 0`, `foreign_in_target = 0`, `refusal_in_target = 0`) |
| [`train/train_kococoa_rslora.py`](train/train_kococoa_rslora.py) | Unified 190 dense + `lm_head` rsLoRA trainer with **Context-Aware Foreign-Mass Purity Loss (`C-FMP`)**, Two-Pass ORPO & Model Soups |
| [`train/soup_peft_adapters.py`](train/soup_peft_adapters.py) | Weight-space PEFT adapter souping utility with exact functional delta cosine verification |
| [`convert/convert_qwen4_lora_to_gguf.py`](convert/convert_qwen4_lora_to_gguf.py) | Mathematically exact `qwen4exp` PEFT → `llama.cpp` GGUF v3 LoRA converter (handles Gated DeltaNet V-head reorder, shared-input fusion, `output.weight`, and `rsLoRA`) |
| [`eval/benchmark_suite.py`](eval/benchmark_suite.py) | 8-category automated benchmark harness (KorQuAD, Belebele, KoMT-Bench, Reasoning, Translation, Live Python Coding, Parallel `<tool_call>`, Refusal-Neutral) |
| [`eval/generate_charts.py`](eval/generate_charts.py) | Reproduces `assets/banner.png` and `assets/benchmark_chart.png` |
| [`benchmarks/`](benchmarks/) | Complete raw JSON logs from all 5 benchmark configs (3,480 runs), `training_metrics.json`, and `dataset_stats.json` |
| [`configs/adapter_config.json`](configs/adapter_config.json) | Exact PEFT rsLoRA topology (`r=16` dense, `r=24` `lm_head`, `use_rslora=true`, `0 modules_to_save`) |
| [`scripts/`](scripts/) | One-command weight downloader, `llama.cpp` / `GSQ-RCO` launchers, and PyTorch PEFT inference script |

---

## Quick Start

### 1. Download Weights from Hugging Face

```bash
pip install huggingface-hub

# Download the 33.05 MB standalone GGUF F16 LoRA
python scripts/download_adapter.py --format gguf --out-dir ./downloads

# Or download the PyTorch PEFT adapter (66.1 MB)
python scripts/download_adapter.py --format peft --out-dir ./downloads
```

### 2. Run with `llama.cpp` (Standard GGUFs — Unsloth / dealignai / bartowski / ggml-org)

```bash
./scripts/run_llamacpp.sh Qwen4-35B-A3B-Q4_K_XL.gguf downloads/qwen4-35b-a3b-kococoa-rslora-f16.gguf
```

Or directly:
```bash
llama-server \
  -m Qwen4-35B-A3B-Q4_K_XL.gguf \
  --lora downloads/qwen4-35b-a3b-kococoa-rslora-f16.gguf \
  -ngl 99 -c 32768 --jinja --port 8080
```

### 3. Run with `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (16 GB VRAM — `--ple` required)

```bash
./scripts/run_gsq_rco.sh Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf downloads/qwen4-35b-a3b-kococoa-rslora-f16.gguf
```

### 4. Run with PyTorch `transformers` + `peft`

```bash
python scripts/inference_peft.py \
  --base Qwen/Qwen4-35B-A3B \
  --adapter darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA \
  --subfolder peft
```

> **LM Studio / KoboldCpp**: Select `qwen4-35b-a3b-kococoa-rslora-f16.gguf` in the LoRA slot with **Scale `1.0`** (no companion LoRA or `kr_pure` logit bias required).

---

## Full-Scale 3,480-Run Benchmarks

All 5 configurations were evaluated identically on the same live `llama-server` (`dealignai-Qwen4-35B-A3B-Q6_K`, **`kr_pure=off`**, deterministic seed, RTX 5090 32 GB) across **696 prompts × 5 configs = 3,480 runs** (`eval_overlap = 0`, 8,187 eval prompts/passages blacklisted prior to training). Raw JSON logs are included in [`benchmarks/`](benchmarks/).

<div align="center">
  <img src="assets/benchmark_chart.png" alt="Full-Scale 3,480-Run 4-Panel Benchmark Chart" width="100%">
</div>

| Configuration (`kr_pure=off`) | KorQuAD 1.0 dev<br>EM / F1 (n=300) | Belebele KO<br>Pure OOD (n=300) | KoMT-Bench Leak<br>Resp % (n=80) | Foreign Chars<br>per 10k | Broken<br>Splices | Reasoning<br>(low/hi/xhi) | Python<br>Coding | Parallel<br>`<tool_call>` | Refusal<br>Neutral | Speed<br>(RTX 5090) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Stock (`Q6_K`) | 61.67% / 81.83 | 81.00% | 48.8% (39/80) | 40.32 | 5 | 100.0% | 100.0% | 100.0% | 50.0%* | 132.9 tok/s |
| LPFchan (`output.weight` only, 17.7 MB) | 61.67% / 81.82 | 81.67% | 8.8% (7/80) | 14.99 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 132.4 tok/s |
| LangLock-KO (backbone only, 30.6 MB) | 60.33% / 79.54 | 91.00% | 6.2% (5/80) | 2.82 | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 95.6 tok/s |
| LPFchan + LangLock-KO (2-file stack, 48.3 MB) | 55.33% / 76.66 | 90.67% | 3.8% (3/80) | 2.06 | 1 | 100.0% | 66.7% | 100.0% | 100.0% | 97.0 tok/s |
| **KoCocoa-rsLoRA v1 (Ours, 1-file, 33.05 MB) ★** | **84.00% / 93.70** | **92.00%** | **1.2% (1/80)** | **0.70** | **0** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **84.7 tok/s** |

<sub>*Base Stock failed the Refusal-Neutral cleanliness check due to mid-sentence Hanzi/English leakage (`Lips가`, `再无别无二`), not refusal. Runtime `--lora` over 191 dense+head projections trades decode speed (`132.9 → 84.7 tok/s`) for substantial Korean comprehension (`+11.0%p` OOD Belebele, `+22.3%p` KorQuAD EM) and fluency gains; merging into weights removes runtime overhead.</sub>

---

## Before / After & Compatible Models

<div align="center">
  <img src="assets/ko_comparison_card.png" alt="Unedited Before/After Comparison and Compatible GGUF Cheat Sheet" width="100%">
</div>

### Compatible Base Models (`qwen4exp`)

| Base Model / Quant Repository | Formats / Quants | Status | Notes |
|---|---|---|---|
| `dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF` | `Q6_K`, `Q4_K_M`, `Q8_0` | Benchmarked (3,480 runs) | Primary full-scale benchmark host; 100% refusal-neutral |
| `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | `IQ3_XXS` (~14 GB), `IQ3_S`, `Q2_K_XL` | Schema-Verified (191/191) | Zero weight rotation; high-precision targets preserved. Run with `--ple --lora` |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_XL`, `Q4_K_M`, `Q6_K`, `Q8_0` | Schema-Verified (191/191) | Standard `qwen4exp`; drop-in `--lora` |
| `ggml-org` / `bartowski` / `Heretic` / `AtomicChat` | Standard `qwen4exp` GGUFs | Schema-Verified (191/191) | Works on both stock and abliterated/uncensored builds |
| `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` | PyTorch / `peft` / `vLLM` | Trained Base | Native PEFT weights in HF `subfolder="peft"` |

---

## Reproducing the Pipeline

### Architecture & Context-Aware Foreign-Mass Purity (`C-FMP`)

We adapt **191 standard `qwen4exp` projections** (`17,313,792` trainable params = `0.0312%` of total parameters) while keeping all **256 routed MoE experts completely frozen**:
- **Full Attention (10 layers)**: `self_attn.{q,k,v,o}_proj` (`r=16, α=16`)
- **Gated DeltaNet (30 layers)**: `linear_attn.out_proj` (`r=16, α=16`, V-head permuted on GGUF export)
- **Shared MoE Expert (40 layers)**: `mlp.shared_expert.{gate,up,down}_proj` (`r=16, α=16`)
- **Vocabulary Output Head (1)**: `lm_head` → `output.weight` (`r=24, α=24`, `use_rslora=True`)

Across the 248,320-token Qwen4 vocabulary, `build_vocab_purity_masks()` identifies `6,793` Hangul target tokens ($H$) and `92,984` non-KO/EN foreign tokens ($F$: CJK Hanzi, Japanese Kana, Cyrillic, Arabic, Thai, Devanagari) and optimizes:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{purity}} \cdot \frac{1}{|H|} \sum_{t : y_t \in H} \Bigl( -\log\bigl(1 - \sum_{v \in F} P_\theta(v \mid x_{<t})\bigr) \Bigr), \quad \lambda_{\text{purity}} = 1.50$$

At English, code, JSON, math, and `<tool_call>` positions ($y_t \notin H$), the purity gradient is identically **`0.00000`**.

### Step-by-Step Commands

```bash
pip install -r requirements.txt

# 1. Build clean-room Korean SFT + isolated Eval sets (CPU-only, eval_overlap=0)
python data/build_sft_dataset.py --out-dir ./dataset_out

# 2. Train KoCocoa-rsLoRA (tested on 1x 96 GB GPU with Qwen/Qwen4-35B-A3B-FP8)
python train/train_kococoa_rslora.py \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --sft-train ./dataset_out/processed/sft_train.jsonl \
  --sft-val ./dataset_out/processed/sft_val.jsonl \
  --dpo-train ./dataset_out/processed/dpo_open.jsonl \
  --out ./out/kococoa

# 3. Convert any pure-LoRA Qwen4-35B-A3B PEFT adapter to bit-exact llama.cpp GGUF
python convert/convert_qwen4_lora_to_gguf.py \
  ./out/kococoa/sft-final \
  --outfile ./out/qwen4-35b-a3b-kococoa-rslora-f16.gguf \
  --outtype f16 \
  --name "Qwen4-35B-A3B-KoCocoa-rsLoRA"

# 4. Run the 8-category Korean benchmark suite against a live llama-server
python eval/benchmark_suite.py \
  --base-url http://127.0.0.1:8080 \
  --eval-dir ./dataset_out/eval \
  --tag kococoa_eval \
  --n-korquad 300 --n-belebele 300 --n-komt 80 \
  --out ./out/eval_result.json
```

---

## 한국어 요약 가이드

**`Qwen4-35B-A3B-KoCocoa-rsLoRA`** 는 기존 Qwen4-35B-A3B(`qwen4exp`) GGUF·BF16 모델에 **33.05 MB짜리 `--lora` 파일 1개만 추가**해 한국어·영어 품질을 끌어올리고 타 언어(한자·일어·키릴 등) 누수를 잡는 오픈소스 어댑터 및 학습/변환/평가 파이프라인입니다.

- **어댑터 다운로드 (Hugging Face)**: https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA
- **호환 베이스 GGUF 모음 (GSQ-RCO · Unsloth · BF16 · 무검열)**: https://huggingface.co/collections/darkdarkcocoa/qwen4-35b-a3b-korean-english-local-stack-kococoa-rslora
- **핵심 실측 결과 (RTX 5090, 3,480회 평가, `eval_overlap=0`)**:
  - **KoMT-Bench (80문항, `kr_pure=off`)**: 이종 스크립트 누수율 `48.8% → 1.2%` (1/80, 1만 자당 0.70자, 깨진 영어 어미 `0건`)
  - **Belebele KO (순수 미학습 OOD, 300문항)**: `81.0% → 92.0%` (`+11.0%p`)
  - **KorQuAD 1.0 dev (300문항, 중복 0건)**: EM `61.7% → 84.0%` / Char F1 `93.7`
  - **추론 · 파이썬 실행 코딩 · 병렬 `<tool_call>` · 영한 번역 · 무검열 보존**: 전 항목 `100%` 무손실
  - **GSQ-RCO (`IQ3_XXS`, ~14 GB)**: 가중치 회전 없음 + 191/191 스키마 일치 → 16 GB VRAM에서 `--ple --lora`로 바로 실행 가능

---

## License & Citation

Released under the **[Apache License 2.0](LICENSE)** (matching `Qwen/Qwen4-35B-A3B`).

```bibtex
@misc{kococoa_rslora_2026,
  title  = {Qwen4-35B-A3B-KoCocoa-rsLoRA: Standalone Korean + English Specialized rsLoRA Adapter with Context-Aware Foreign-Mass Purity},
  author = {darkdarkcocoa},
  year   = {2026},
  url    = {https://github.com/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA}
}
```
