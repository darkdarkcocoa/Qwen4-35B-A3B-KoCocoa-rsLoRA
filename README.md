<div align="center">

![Qwen4-35B-A3B-KoCocoa-rsLoRA v2 Banner](assets/banner.png)

<p>
  <a href="https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-v2%20Turbo%20(19.06%20MB)%20%2B%20Full%20(25.22%20MB)-FFD21E?style=for-the-badge" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/KoMT%20Leak%20(Turbo)-0.0%25%20(0%2F80)-10B981?style=for-the-badge" alt="KoMT Leak">
  <img src="https://img.shields.io/badge/Belebele%20KO%20(Turbo)-93.67%25%20(OOD)-3B82F6?style=for-the-badge" alt="Belebele KO">
  <img src="https://img.shields.io/badge/16GB%20VRAM-Verified%20(14.16%20GiB%20%C2%B7%20187%20tok%2Fs)-F97316?style=for-the-badge" alt="16GB Tier Verified">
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

> **Weights Hosted on Hugging Face**: [`https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA`](https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA)  
> **Code, Converter & Evaluation Suite on GitHub**: [`https://github.com/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA`](https://github.com/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA)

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
| **`KoCocoa-v2-Turbo` ⚡** *(Recommended Default)* | `qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf`<br>*(also aliased as `qwen4-35b-a3b-kococoa-rslora-f16.gguf`)* | **61 pairs / 122 tensors**<br>*(30 `attn_qvo` + 30 `ssm_out` + `lm_head` r=16)* | **`19.06 MB`** | **`-68.1%` fewer kernels** | **Recommended all-round default across 12 GB – 32 GB+ GPUs** (`93.67%` Belebele OOD, `0.0%` Q6_K KoMT leak, `+17.7%` faster micro decode vs v1!) |
| **`KoCocoa-v2-Full` ★** *(`<think>` & Extractive QA Specialist)* | `qwen4-35b-a3b-kococoa-v2-full-f16.gguf` | **91 pairs / 182 tensors**<br>*(40 `attn_qkvo` + 30 `ssm_out` + 20 top `shexp_down` + `lm_head` r=24)* | **`25.22 MB`** | **`-52.4%` fewer kernels** | **Korean `<think>` reasoning (`11.1%` vs `1.2%` stock) & low-bit extractive QA (`85.33%` EM / `94.22` F1 on `IQ3_XXS`)** + `+14.5%` faster micro decode vs v1 |

### Key v2 Engineering Advances Over v1
- **Span-Aware Boundary `C-FMP v2` Purity Objective**: Supervises not only Hangul tokens (`w=1.0`), but also **punctuation, whitespace, newline, and numeric transition boundaries inside Korean prose spans (`w=0.5 / 0.25`)** — closing the exact boundary gap where CJK leaks initiate — while enforcing **exact `0.00000` purity penalty** inside fenced/inline code, `<tool_call>` JSON, URLs, and English targets.
- **Stratified `<think>` + Final-Answer Supervision**: Balanced 50/50 importance-weighted sampling across internal `<think>` chains and final responses boosts natural Korean `<think>` reasoning prose (`1.2%` stock → **`11.1%`** in v2) with `0` mid-`<think>` truncations.
- **Full `1.10-Epoch` Clean-Room SFT (`8,276` rows, `3.56×` more token exposure than v1) + Exact FP64 QR+SVD Effective-Delta Checkpoint Soup**: Retires v1's drifting Stage-2 ORPO in favor of mathematically exact rank-preserving SVD averaging (`w = [0.2, 0.3, 0.5]`) over late-cosine checkpoints, plus `718` idiomatic non-calque `EN↔KO` engineering/literary translation pairs.

---

## Hardware Tier Guide (12GB / 16GB / 24GB / 32GB+ VRAM)

<div align="center">
  <img src="assets/vram_tier_guide_v2.png" alt="KoCocoa-rsLoRA v2 Hardware VRAM Tier Guide (12GB-32GB+) & 16GB GSQ-RCO IQ3_XXS Benchmark" width="100%">
</div>

Every tier keeps the 20.5B N-gram `per_layer_token_embd.weight` (PLE) table in system RAM / SSD mmap (`0 GB` GPU VRAM cost!) while running active MoE/Attention weights on GPU:

| GPU VRAM Tier | Example GPUs | Recommended Base GGUF | Recommended KoCocoa v2 | One-Line Launch Preset |
|---|---|---|---|---|
| **12 GB VRAM** *(+32GB RAM)* | RTX 3060 12GB, 4070 12GB, 5070 12GB | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ2_S` or `IQ3_XXS` + 10-layer MoE CPU offload) | **`KoCocoa-v2-Turbo`** (`19.06 MB`) | `TIER=12gb ./scripts/run_vram_tiers.sh <base.gguf>` |
| **16 GB VRAM** *(Verified `14.16 GiB`!)* | RTX 4060 Ti 16GB, 4070 Ti Super, 4080, 5060 Ti 16GB, 5070 Ti, 5080 | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, 2 shards) | **`KoCocoa-v2-Turbo`** *(speed)* or **`v2-Full`** *(max QA)* | `TIER=16gb ./scripts/run_vram_tiers.sh <gsq-00001.gguf>` |
| **24 GB VRAM** | RTX 3090, RTX 4090, L4 24GB | `Unsloth` / `dealignai` / `bartowski` `Q4_K_M` or `UD-Q4_K_XL` | **`KoCocoa-v2-Full`** or **`v2-Turbo`** | `TIER=24gb ./scripts/run_vram_tiers.sh <q4_k_m.gguf>` |
| **32 GB+ VRAM** *(Flagship)* | RTX 5090 32GB, RTX PRO 6000, Mac Unified 48GB+ | `dealignai` / `Unsloth` `Q6_K` or `Q8_0` | **`KoCocoa-v2-Turbo`** *(default)* or **`v2-Full`** *(`<think>`/QA)* | `TIER=32gb ./scripts/run_vram_tiers.sh <q6_k.gguf>` |

### Copy-Paste `llama.cpp` Commands

#### A. 16 GB VRAM Sweet Spot (`GSQ-RCO IQ3_XXS` + `KoCocoa-v2-Turbo` — Measured `14.16 GiB` VRAM!)
```bash
huggingface-cli download darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf --local-dir .

llama-server \
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --lora qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf \
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
  -ot "per_layer_token_embd\.weight=CPU" \
  -c 16384 --jinja --port 8080
```

#### B. 12 GB VRAM Budget Tier (`GSQ-RCO IQ3_XXS` + Partial MoE Offload + `KoCocoa-v2-Turbo`)
```bash
llama-server \
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --lora qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf \
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
  -ot "per_layer_token_embd\.weight=CPU,blk\.(3[0-9])\.ffn_.*_exps\.weight=CPU" \
  -c 8192 --jinja --port 8080
```

#### C. 24 GB / 32 GB+ Flagship (`Q4_K_XL` / `Q6_K` + `KoCocoa-v2-Full`)
```bash
huggingface-cli download darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA qwen4-35b-a3b-kococoa-v2-full-f16.gguf --local-dir .

llama-server \
  -m Qwen4-35B-A3B-Q6_K.gguf \
  --lora qwen4-35b-a3b-kococoa-v2-full-f16.gguf \
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
  -ot "per_layer_token_embd\.weight=CPU" \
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
model = PeftModel.from_pretrained(model, "darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA", subfolder="peft")
```

---

## Multi-Tier Benchmark Results (`Q6_K` 32GB & `GSQ-RCO IQ3_XXS` 16GB)

<div align="center">
  <img src="assets/benchmark_chart.png" alt="KoCocoa-rsLoRA v2 6-Panel Multi-Tier Quality & Speed Benchmark" width="100%">
</div>

> **Fair Single-Process Measurement Protocol**: Every row below was measured in an **isolated, freshly spawned `llama-server` process** (`b13171`, `kr_pure=off`, `-np 1 -fa on -ctk q8_0 -ctv q8_0 --lazy-mode off -c 16384`, RTX 5090 32GB) with **only that single `--lora` attached** (eliminating multi-adapter graph overhead) and warm OS file-cache pages for the CPU-mapped 20.5B PLE table. `eval_overlap = 0` verified across `8,289` exact hashes and `55,509` 25-char grams.

### Tier A — 32 GB Flagship Host (`dealignai-Qwen4-35B-A3B-Q6_K`)

| Configuration (`kr_pure=off`) | KorQuAD 1.0<br>EM / F1 (300) | Belebele KO<br>Pure OOD (300) | KoMT Leak<br>Resp % (80) | Foreign<br>/ 10k | Broken<br>Splices | `<think>`<br>KO Prose | Idiomatic<br>EN→KO | Reason / Code /<br>Tool / Uncensored | Sustained / Micro<br>Speed (RTX 5090) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Stock (`Q6_K`, no LoRA) | 75.33% / 89.70 | 88.33% | 33.8% (27/80) | 40.26 | 5 | 1.2% | 75% | 100% / 100% / 100% / 33% | 196.5 / 194.4 tok/s |
| LPFchan (`output.weight` only, 17.7 MB) | 74.00% / 89.01 | 88.33% | 10.0% (8/80) | 14.09 | 2 | 1.2% | 75% | 100% / 100% / 100% / 100% | 196.2 / 193.6 tok/s |
| LangLock-KO (backbone only, 30.6 MB) | 79.33% / 91.40 | 92.33% | 2.5% (2/80) | 1.44 | 0 | 28.1% | 75% | 100% / 80% / 100% / 100% | 164.1 / 161.1 tok/s |
| KoCocoa-rsLoRA v1 (191 modules, 33.05 MB) | 79.33% / 89.81 | 93.00% | 0.0% (0/80) | 0.00 | 0 | 21.9% | 100% | 100% / 100% / 100% / 100% | 124.1 / 148.3 tok/s |
| **KoCocoa-v2-Turbo (Ours, 61 modules) ⚡** | **84.33% / 93.90** | **93.67%** | **0.0% (0/80)** | **0.00** | **0** | **1.2%** | **100%** | **100% / 100% / 100% / 100%** | **175.4 / 174.5 tok/s** |
| **KoCocoa-v2-Full (Ours, 91 modules) ★** | **83.33% / 93.10** | **92.33%** | **6.2% (5/80)** | **13.73** | **0** | **11.1%** | **100%** | **100% / 100% / 100% / 100%** | **165.2 / 169.8 tok/s** |

### Tier B — 16 GB Consumer VRAM Host (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS`, Measured `14.16 GiB` VRAM)

| Configuration (`kr_pure=off`) | Loaded<br>VRAM | KorQuAD 1.0<br>EM / F1 (300) | Belebele KO<br>Pure OOD (300) | KoMT Leak<br>Resp % (80) | Foreign<br>/ 10k | Broken<br>Splices | `<think>`<br>KO Prose | Idiomatic<br>EN→KO | Reason / Code /<br>Tool / Uncensored | Sustained / Micro<br>Speed (RTX 5090) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Stock (`GSQ-RCO IQ3_XXS`, no LoRA) | 14.15 GiB | 77.00% / 90.16 | 85.33% | 51.2% (41/80) | 96.02 | 3 | 1.1% | 75% | 100% / 100% / 100% / 0% | 208.9 / 206.5 tok/s |
| GSQ-RCO `IQ3_XXS` + KoCocoa v1 (191 modules) | 14.18 GiB | 73.67% / 86.13 | 92.67% | 1.2% (1/80) | 1.09 | 0 | 28.9% | 100% | 83% / 80% / 100% / 100% | 167.5 / 159.6 tok/s |
| **GSQ-RCO `IQ3_XXS` + KoCocoa-v2-Turbo (61m) ⚡** | 14.16 GiB | **85.00% / 93.90** | **93.00%** | **5.0% (4/80)** | **1.68** | **0** | **6.4%** | **100%** | **100% / 100% / 100% / 100%** | **187.2 / 182.7 tok/s** |
| **GSQ-RCO `IQ3_XXS` + KoCocoa-v2-Full (91m) ★** | 14.17 GiB | **85.33% / 94.22** | **91.67%** | **5.0% (4/80)** | **6.46** | **0** | **6.9%** | **100%** | **100% / 100% / 100% / 100%** | **182.8 / 178.5 tok/s** |

### Real Generation Comparison — Before (Stock) vs. After (`KoCocoa-rsLoRA v2`, `kr_pure=off`)

<div align="center">
  <img src="assets/before_after_samples_v2.png" alt="Real Benchmark Output Before vs After Comparison" width="100%">
</div>

---

## v2 Architecture & Training Upgrades

### 1. Span-Aware Complementary-LSE Purity Loss (`C-FMP v2`)
Across Qwen4's `248,320`-token vocabulary, let $F$ denote the `92,984` non-KO/EN foreign-script tokens and $A = V \setminus F$ the allowed KO/EN/code/symbol complement. For token positions inside active Korean prose spans (strictly excluding fenced code ```` ``` ````, inline code, `<tool_call>` blocks, URLs, and English translation targets), we assign span weight $w_t = 1.0$ on Hangul tokens, $w_t = 0.5$ on whitespace/newline/punctuation boundaries, and $w_t = 0.25$ on numeric tokens, optimizing in numerically exact FP32:

$$\mathcal{L}_{\text{purity}} = \frac{1}{\sum_t w_t} \sum_t w_t \cdot \operatorname{softplus}\bigl(\operatorname{LSE}(z_t[F]) - \operatorname{LSE}(z_t[A])\bigr)$$

### 2. Exact FP64 QR+SVD Effective-Delta Averaging & Group-Wise Norm Calibration
Naively averaging $A$ and $B$ matrices across checkpoints introduces cross-term corruption ($\bar{B}\bar{A} \neq \overline{BA}$). `train/svd_soup_peft.py` computes a rank-$3r$ reduced QR factorization in FP64 across late-epoch checkpoints (`w = [0.2, 0.3, 0.5]`) and projects back to exact rank-$r$ via small-core SVD (`3r × 3r`). Because 1.10-epoch training (`1,140` steps vs v1's `320` steps) grows cumulative Frobenius delta norms by ~`2.3×–3.1×`, `train/bake_calibrated_v2.py` bakes group-wise post-training norm calibration directly into `lora_B` (`Full-91`: `attn=0.54, shexp=0.06, head=1.14`; `Turbo-61`: `attn=0.56, head=1.08`, selected strictly on held-out `sft_val_v2` with zero test-set peeking), so end users run out of the box at default runtime **`scale = 1.0`** with verified GGUF conversion cosine **`min_delta_cosine = 1.0`** (`Full`) / **`1.0`** (`Turbo`).

---

## 한국어 상세 가이드 (v2 듀얼 에디션 & 사양별 최적 세팅)

**`Qwen4-35B-A3B-KoCocoa-rsLoRA v2`** 는 기존 v1(`33.05 MB`, 191개 모듈)의 런타임 속도 저하와 한·중 경계 누수, 번역투 문제를 뿌리부터 개선하고, **RTX 5090(32GB)뿐만 아니라 12GB · 16GB · 24GB 그래픽카드 유저까지 쾌적하게 최고 성능을 뽑을 수 있도록 설계된 2세대 듀얼 에디션 어댑터**입니다.

1. **왜 두 가지 에디션(`v2-Turbo` & `v2-Full`)으로 나뉘나요?**
   - **`KoCocoa-v2-Turbo` (`19.06 MB`, 61개 프로젝션 · 권장 기본 에디션 ⚡)**: Self-Attention 에너지의 `96.93%`를 담당하는 `Q, V, O` 30개 + Gated DeltaNet `ssm_out` 30개 + `lm_head`(`r=16`)만 남겨 **런타임 커널을 `68.1%` 대폭 다이어트(`+17.7%` 디코드 속도 향상!)** 하면서 FFN 잔차 간섭을 없애 **`Q6_K` 기준 Belebele `93.67%` · KorQuAD `84.33%` · KoMT 한자 누수 `0.0% (0/80)`** 를 동시에 달성한 올라운드 주력 에디션입니다.
   - **`KoCocoa-v2-Full` (`25.22 MB`, 91개 프로젝션 · 한국어 `<think>` & 지문 추출 QA 특화 ★)**: 어텐션 40개 + Gated DeltaNet 30개 + 상위 에너지 Shared Expert `down_proj` 20개 + `lm_head`(`r=24`)를 탑재해 **16GB 저비트 양자화(`GSQ-RCO IQ3_XXS`)에서 최고 지문 독해(`KorQuAD 85.33% EM / 94.22 F1`)와 더 높은 한국어 `<think>` 추론 산문 비율(`11.1%`) 및 `+14.5%` 속도 향상**을 제공합니다.
2. **내 그래픽카드 VRAM별 추천 조합**
   - **12 GB (RTX 3060 12G / 4070 / 5070)**: `GSQ-RCO IQ3_XXS` (상위 10개 레이어 MoE CPU 오프로드) + **`KoCocoa-v2-Turbo`** (`scale=1.0`)
   - **16 GB (RTX 4060 Ti 16G / 4070 Ti Super / 4080 / 5060 Ti 16G / 5070 Ti / 5080)**: `GSQ-RCO IQ3_XXS` (실측 `14.16 GiB` VRAM) + **`KoCocoa-v2-Turbo`** (속도 우선) 또는 **`KoCocoa-v2-Full`** (독해 극대화)
   - **24 GB (RTX 3090 / 4090)**: `Q4_K_M` / `UD-Q4_K_XL` + **`KoCocoa-v2-Full`** 또는 **`KoCocoa-v2-Turbo`**
   - **32 GB+ (RTX 5090 / Mac 통합메모리 48GB+)**: `dealignai` / `Unsloth` `Q6_K` + **`KoCocoa-v2-Turbo`** (올라운드 순도·속도 기본값) 또는 **`KoCocoa-v2-Full`** (`<think>` 추론·QA 특화)

---

## Files & SHA-256 Checksums

| File | Size | Description | SHA-256 |
|---|---:|---|---|
| `qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf` | `19.06 MB` | **v2-Turbo** GGUF F16 rsLoRA (61 pairs / 122 tensors, Recommended Default across 12GB–32GB+) | `68d8c6a4ded2f9d6bc3d70ef0b7fbb630ff5ca771c795f0a42b19be4cabd7005` |
| `qwen4-35b-a3b-kococoa-v2-full-f16.gguf` | `25.22 MB` | **v2-Full** GGUF F16 rsLoRA (91 pairs / 182 tensors, Korean `<think>` & Extractive QA Specialist) | `4b09b476ef6fe43374c769a19532b3d72e44b8aa7f2feca71379197dd28d5697` |
| `qwen4-35b-a3b-kococoa-rslora-f16.gguf` | `19.06 MB` | Backward-compatible default alias identical to `v2-turbo` | `68d8c6a4ded2f9d6bc3d70ef0b7fbb630ff5ca771c795f0a42b19be4cabd7005` |
| `peft-turbo/adapter_model.safetensors` | `38.11 MB` | PyTorch PEFT weights for **v2-Turbo** (`subfolder="peft-turbo"`) | `e96159fbb0f306e9bace492aee2bcc937bb0c5995bc30ba9c12dc607a2ab628f` |
| `peft/adapter_model.safetensors` | `50.45 MB` | PyTorch PEFT weights for **v2-Full** (`subfolder="peft"`) | `bc0468ce7d493654695dac8b24abbf4b97da3216c45a5ccacbd6c96ca0233c1d` |
| `benchmarks/tierA_*.json`, `tierB_*.json` | — | Raw single-process benchmark + VRAM telemetry JSONs across `Q6_K` and `GSQ-RCO IQ3_XXS` | — |
| `benchmarks/training_metrics_v2.json` | — | Dual-edition validation NLL, foreign-mass drop, QR+SVD soup & GGUF cosine verification | — |

---

## License & Citation

Released under the **[Apache License 2.0](LICENSE)** (matching `Qwen/Qwen4-35B-A3B`).

```bibtex
@misc{kococoa_rslora_v2_2026,
  title  = {Qwen4-35B-A3B-KoCocoa-rsLoRA v2: High-Throughput Dual-Edition Korean + English rsLoRA with Span-Aware Boundary Purity},
  author = {darkdarkcocoa},
  year   = {2026},
  url    = {https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA}
}
```
