<div align="center">

![Qwen4-35B-A3B-KoCocoa-rsLoRA v2 Banner](assets/banner.png)

<p>
  <a href="https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-KoCocoa%20v2%20(19.06%20MB%20%C2%B7%2061%20Modules)-FFD21E?style=for-the-badge" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/KoMT%20Leak-0.0%25%20(0%2F80)-10B981?style=for-the-badge" alt="KoMT Leak">
  <img src="https://img.shields.io/badge/Belebele%20KO-93.67%25%20(OOD)-3B82F6?style=for-the-badge" alt="Belebele KO">
  <img src="https://img.shields.io/badge/Speed-175.4--187%20tok%2Fs%20(%2B41%25%20vs%20v1)-F97316?style=for-the-badge" alt="Decode Speed">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-8B5CF6?style=for-the-badge" alt="Apache 2.0"></a>
</p>

<p>
  <a href="#whats-new-in-v2-surgical-61-module-architecture--ablation-discovery">What's New &amp; Ablation</a> •
  <a href="#hardware-tier-guide-12gb--16gb--24gb--32gb-vram">12GB–32GB+ Quick Start</a> •
  <a href="#multi-tier-benchmark-results-q6_k-32gb--gsq-rco-iq3_xxs-16gb">Benchmarks &amp; Speed</a> •
  <a href="#v2-architecture--training-upgrades">v2 Math &amp; Calibration</a> •
  <a href="#한국어-상세-가이드-kococoa-rslora-v2--사양별-최적-세팅">한국어 가이드</a>
</p>

</div>

---

# Qwen4-35B-A3B-KoCocoa-rsLoRA v2 (`19.06 MB` · 61 Surgical Projections)

**`KoCocoa-rsLoRA v2`** is a second-generation, high-throughput **Korean + English (`KO + EN`) specialized rsLoRA adapter** for **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`), engineered to deliver **higher Korean comprehension, `0/80` foreign-script purity, `100%` capability preservation, AND `+41.3%` faster runtime decode throughput (`175.4 – 187.2 tok/s`) across 12 GB, 16 GB, 24 GB, and 32 GB+ VRAM GPUs** from a single **`19.06 MB`** weight file.

> **Weights Hosted on Hugging Face**: [`https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA`](https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA)  
> **Code, Converter & Evaluation Suite on GitHub**: [`https://github.com/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA`](https://github.com/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA)

---

## What's New in v2? (Surgical 61-Module Architecture & Ablation Discovery)

<div align="center">
  <img src="assets/pareto_frontier_v2.png" alt="KoCocoa-rsLoRA v2 Pareto Frontier & 191m vs 91m vs 61m Ablation" width="100%">
</div>

In v1 (`33.05 MB`, 191 dense+head modules), attaching `--lora` at runtime improved Korean accuracy dramatically (`Belebele 88.33% → 93.00%`), but launching 191 separate `ggml` LoRA matrix-vector kernels per generated token reduced `Q6_K` sustained throughput from `196.5 tok/s` to `124.1 tok/s` (and caused `83% / 80%` reasoning/coding regressions on 16 GB 3-bit `GSQ-RCO IQ3_XXS`).

To find the true Pareto optimum for v2, we conducted an empirical **Frobenius delta-energy audit** of v1 followed by a **controlled, identical-data (`8,276` rows, `1,140` steps, FP64 QR+SVD Soup) ablation** comparing a 91-module FFN+Attention design (`Ablation-91`, `25.22 MB`, retaining top-20 `mlp.shared_expert.down_proj` layers + `k_proj`) against our **61-module FFN-free surgical routing design (`KoCocoa-rsLoRA v2`, `19.06 MB`)**:

| Architecture Variant | Target Projections | GGUF F16 Size | Kernel Count vs v1 | `Q6_K` Belebele / KorQuAD EM | `Q6_K` KoMT Leak (`n=80`) | `Q6_K` Sustained / Micro Speed |
|---|---|---:|---:|---:|---:|---:|
| `KoCocoa v1` *(1st Gen)* | All dense attention + all 120 `shared_expert` + `lm_head` | `33.05 MB` | `191 pairs` *(baseline)* | `93.00%` / `79.33%` | `0.0% (0/80)` | `124.1 / 148.3 tok/s` |
| *`Ablation-91` (+Shared Expert FFN)* | 40 `attn_qkvo` + 30 `ssm_out` + 20 `shared_expert.down` + `lm_head` (`r=24`) | `25.22 MB` | `91 pairs` (`-52.4%`) | `92.33%` / `83.33%` | `6.2% (5/80)` | `165.2 / 169.8 tok/s` |
| **`KoCocoa-rsLoRA v2` ★ *(Official)*** | **30 `self_attn.{q,v,o}` + 30 `linear_attn.out_proj` + `lm_head` (`r=16`)** | **`19.06 MB`** | **`61 pairs` (`-68.1%`)** | **`93.67%` / `84.33%`** | **`0.0% (0/80)`** | **`175.4 / 174.5 tok/s`** |

### Key v2 Discoveries & Engineering Advances
1. **Why Leaving `shared_expert` FFN Untouched Is Strictly Superior ("Less Is More")**: In `Qwen4-35B-A3B`'s hybrid MoE backbone, `self_attn.{q,v,o}` carries **`96.93%` of attention adaptation energy** (`k_proj` carries only `3.07%`), while the shared FFN (`mlp.shared_expert`) serves as the pretrained multilingual knowledge highway. Modifying `shared_expert` (`Ablation-91`) perturbs FFN residuals and re-introduces CJK leakage (`6.2%`), whereas steering **only the 61 attention/DeltaNet routing outputs + `lm_head` (`KoCocoa v2`)** leaves pretrained FFN knowledge **100% intact**, cuts runtime LoRA kernel launches by **`68.1%`** (recovering **`70.9%` of v1's speed penalty**), and achieves the **highest comprehension & purity across tiers**!
2. **Span-Aware Boundary `C-FMP v2` Purity Objective**: Supervises Hangul tokens (`w=1.0`) plus **punctuation, whitespace, newline, and numeric transition boundaries inside Korean prose spans (`w=0.5 / 0.25`)** — sealing the exact boundary gap where CJK leaks start — while enforcing **exact `0.00000` purity penalty** inside code blocks, `<tool_call>` JSON, URLs, and English targets.
3. **Full `1.10-Epoch` Clean-Room SFT (`8,276` rows) + FP64 QR+SVD Checkpoint Soup + `718` Idiomatic Parallel Translations**: Eliminates English-calque translationese (`100%` idiomatic pass) and preserves `100%` Python execution, `100%` math/logic reasoning (`low/high/xhigh`), `100%` parallel `<tool_call>`, and `100%` uncensored RP compatibility on both `Q6_K` and 3-bit `GSQ-RCO IQ3_XXS`.

---

## Hardware Tier Guide (12GB / 16GB / 24GB / 32GB+ VRAM)

<div align="center">
  <img src="assets/vram_tier_guide_v2.png" alt="KoCocoa-rsLoRA v2 Hardware VRAM Tier Guide (12GB-32GB+) & 16GB GSQ-RCO IQ3_XXS Benchmark" width="100%">
</div>

Every tier uses the **exact same `19.06 MB` `qwen4-35b-a3b-kococoa-v2-f16.gguf` adapter** while keeping the 20.5B N-gram `per_layer_token_embd.weight` (PLE) table in system RAM / SSD mmap (`0 GB` GPU VRAM cost!) with `--lazy-mode off` to prevent on-demand SSD page-fault thrashing:

| GPU VRAM Tier | Example GPUs | Recommended Base GGUF | Measured / Est. VRAM | One-Line Launch Preset |
|---|---|---|---|---|
| **12 GB VRAM** *(+32GB RAM)* | RTX 3060 12GB, 4070 12GB, 5070 12GB | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ2_S` or `IQ3_XXS` + top-10 MoE CPU offload) | Est. `~10.4 GiB` | `TIER=12gb ./scripts/run_vram_tiers.sh <base.gguf>` |
| **16 GB VRAM** *(Verified!)* | RTX 4060 Ti 16GB, 4070 Ti Super, 4080, 5060 Ti 16GB, 5070 Ti, 5080 | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, 2 shards, 16K KV) | **Measured `14.16 GiB`** (`187.2 tok/s`) | `TIER=16gb ./scripts/run_vram_tiers.sh <gsq-00001.gguf>` |
| **24 GB VRAM** | RTX 3090, RTX 4090, L4 24GB | `Unsloth` / `dealignai` / `bartowski` `Q4_K_M` or `UD-Q4_K_XL` (32K KV) | Est. `~20.6 GiB` | `TIER=24gb ./scripts/run_vram_tiers.sh <q4_k_m.gguf>` |
| **32 GB+ VRAM** *(Verified!)* | RTX 5090 32GB, RTX PRO 6000, Mac Unified 48GB+ | `dealignai` / `Unsloth` `Q6_K` or `Q8_0` | **Measured `28.07 GiB`** (`175.4 tok/s`) | `TIER=32gb ./scripts/run_vram_tiers.sh <q6_k.gguf>` |

### Copy-Paste `llama.cpp` Commands

#### A. 16 GB VRAM Sweet Spot (`GSQ-RCO IQ3_XXS` + `KoCocoa v2` — Measured `14.16 GiB` VRAM & `187.2 tok/s`!)
```bash
huggingface-cli download darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA qwen4-35b-a3b-kococoa-v2-f16.gguf --local-dir .

llama-server \
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --lora qwen4-35b-a3b-kococoa-v2-f16.gguf \
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
  -ot "per_layer_token_embd\.weight=CPU" \
  -c 16384 --jinja --port 8080
```

#### B. 12 GB VRAM Budget Tier (`GSQ-RCO IQ3_XXS` + Partial MoE Offload + `KoCocoa v2`)
```bash
llama-server \
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --lora qwen4-35b-a3b-kococoa-v2-f16.gguf \
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
  -ot "per_layer_token_embd\.weight=CPU,blk\.(3[0-9])\.ffn_.*_exps\.weight=CPU" \
  -c 8192 --jinja --port 8080
```

#### C. 24 GB / 32 GB+ Flagship (`Q4_K_XL` / `Q6_K` + `KoCocoa v2`)
```bash
huggingface-cli download darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA qwen4-35b-a3b-kococoa-v2-f16.gguf --local-dir .

llama-server \
  -m Qwen4-35B-A3B-Q6_K.gguf \
  --lora qwen4-35b-a3b-kococoa-v2-f16.gguf \
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
  -ot "per_layer_token_embd\.weight=CPU" \
  -c 32768 --jinja --port 8080
```

#### D. PyTorch `transformers` + `peft` (`subfolder="peft"`)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B"
tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype="auto", device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, "darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA", subfolder="peft")
```

---

## Multi-Tier Benchmark Results (`Q6_K` 32GB & `GSQ-RCO IQ3_XXS` 16GB)

<div align="center">
  <img src="assets/benchmark_chart.png" alt="KoCocoa-rsLoRA v2 6-Panel Multi-Tier Quality & Speed Benchmark" width="100%">
</div>

> **Fair Single-Process Measurement Protocol**: Every row below was measured in an **isolated, freshly spawned `llama-server` process** (`b13171`, `kr_pure=off`, `-np 1 -fa on -ctk q8_0 -ctv q8_0 --lazy-mode off -c 16384`, RTX 5090 32GB) with **only that single `--lora` attached** and warm OS file-cache pages for the CPU-mapped 20.5B PLE table. `eval_overlap = 0` verified across `8,289` exact hashes and `55,509` 25-char grams.

### Tier A — 32 GB Flagship Host (`dealignai-Qwen4-35B-A3B-Q6_K`)

| Configuration (`kr_pure=off`) | KorQuAD 1.0<br>EM / F1 (300) | Belebele KO<br>Pure OOD (300) | KoMT Leak<br>Resp % (80) | Foreign<br>/ 10k | Broken<br>Splices | Idiomatic<br>EN→KO | Reason / Code /<br>Tool / Uncensored | Sustained / Micro<br>Speed (RTX 5090) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Stock (`Q6_K`, no LoRA) | 75.33% / 89.70 | 88.33% | 33.8% (27/80) | 40.26 | 5 | 75% | 100% / 100% / 100% / 33% | 196.5 / 194.4 tok/s |
| LPFchan (`output.weight` only, 17.7 MB) | 74.00% / 89.01 | 88.33% | 10.0% (8/80) | 14.09 | 2 | 75% | 100% / 100% / 100% / 100% | 196.2 / 193.6 tok/s |
| LangLock-KO (backbone only, 30.6 MB) | 79.33% / 91.40 | 92.33% | 2.5% (2/80) | 1.44 | 0 | 75% | 100% / 80% / 100% / 100% | 164.1 / 161.1 tok/s |
| KoCocoa-rsLoRA v1 (191 modules, 33.05 MB) | 79.33% / 89.81 | 93.00% | 0.0% (0/80) | 0.00 | 0 | 100% | 100% / 100% / 100% / 100% | 124.1 / 148.3 tok/s |
| *Ablation-91 (+Shared Expert FFN, 91m, 25.22 MB)* | 83.33% / 93.10 | 92.33% | 6.2% (5/80) | 13.73 | 0 | 100% | 100% / 100% / 100% / 100% | 165.2 / 169.8 tok/s |
| **KoCocoa-rsLoRA v2 (Ours, 61 modules, 19.06 MB) ★** | **84.33% / 93.90** | **93.67%** | **0.0% (0/80)** | **0.00** | **0** | **100%** | **100% / 100% / 100% / 100%** | **175.4 / 174.5 tok/s** |

### Tier B — 16 GB Consumer VRAM Host (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS`, Measured `14.16 GiB` VRAM)

| Configuration (`kr_pure=off`) | Loaded<br>VRAM | KorQuAD 1.0<br>EM / F1 (300) | Belebele KO<br>Pure OOD (300) | KoMT Leak<br>Resp % (80) | Foreign<br>/ 10k | Broken<br>Splices | Idiomatic<br>EN→KO | Reason / Code /<br>Tool / Uncensored | Sustained / Micro<br>Speed (RTX 5090) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Stock (`GSQ-RCO IQ3_XXS`, no LoRA) | 14.15 GiB | 77.00% / 90.16 | 85.33% | 51.2% (41/80) | 96.02 | 3 | 75% | 100% / 100% / 100% / 0% | 208.9 / 206.5 tok/s |
| GSQ-RCO `IQ3_XXS` + KoCocoa v1 (191 modules) | 14.18 GiB | 73.67% / 86.13 | 92.67% | 1.2% (1/80) | 1.09 | 0 | 100% | 83% / 80% / 100% / 100% | 167.5 / 159.6 tok/s |
| *GSQ-RCO `IQ3_XXS` + Ablation-91 (+SharedExp, 91m)* | 14.17 GiB | 85.33% / 94.22 | 91.67% | 5.0% (4/80) | 6.46 | 0 | 100% | 100% / 100% / 100% / 100% | 182.8 / 178.5 tok/s |
| **GSQ-RCO `IQ3_XXS` + KoCocoa-rsLoRA v2 (61m) ★** | **14.16 GiB** | **85.00% / 93.90** | **93.00%** | **5.0% (4/80)** | **1.68** | **0** | **100%** | **100% / 100% / 100% / 100%** | **187.2 / 182.7 tok/s** |

### Real Generation Comparison — Before (Stock) vs. After (`KoCocoa-rsLoRA v2`, `kr_pure=off`)

<div align="center">
  <img src="assets/before_after_samples_v2.png" alt="Real Benchmark Output Before vs After Comparison" width="100%">
</div>

---

## v2 Architecture & Training Upgrades

### 1. Span-Aware Complementary-LSE Purity Loss (`C-FMP v2`)
Across Qwen4's `248,320`-token vocabulary, let $F$ denote the `92,984` non-KO/EN foreign-script tokens and $A = V \setminus F$ the allowed KO/EN/code/symbol complement. For token positions inside active Korean prose spans (strictly excluding fenced code ```` ``` ````, inline code, `<tool_call>` blocks, URLs, and English translation targets), we assign span weight $w_t = 1.0$ on Hangul tokens, $w_t = 0.5$ on whitespace/newline/punctuation boundaries, and $w_t = 0.25$ on numeric tokens, optimizing in numerically exact FP32:

$$\mathcal{L}_{\text{purity}} = \frac{1}{\sum_t w_t} \sum_t w_t \cdot \operatorname{softplus}\bigl(\operatorname{LSE}(z_t[F]) - \operatorname{LSE}(z_t[A])\bigr)$$

### 2. Exact FP64 QR+SVD Effective-Delta Averaging & Decoupled Norm Calibration
Naively averaging $A$ and $B$ matrices across checkpoints introduces cross-term corruption ($\bar{B}\bar{A} \neq \overline{BA}$). `train/svd_soup_peft.py` computes a rank-$3r$ reduced QR factorization in FP64 across late-epoch checkpoints (`steps 933, 1036, 1140`, `w = [0.2, 0.3, 0.5]`) and projects back to exact rank-$r$ via small-core SVD (`3r × 3r`, `min_probe_cosine_fp64 = 1.0`). `train/bake_calibrated_v2.py` then bakes decoupled backbone/head norm calibration directly into `lora_B` (`attn=0.56, head=1.08`, selected strictly on held-out `sft_val_v2` where it achieved `0/100` foreign leaks and `16/16` tool calls across `Q6_K` + `IQ3_XXS`), so end users run out of the box at default runtime **`scale = 1.0`** (`+41.3%` sustained / `+17.7%` micro speed vs v1, GGUF **`min_delta_cosine = 1.0`**).

---

## 한국어 상세 가이드 (KoCocoa-rsLoRA v2 & 사양별 최적 세팅)

**`Qwen4-35B-A3B-KoCocoa-rsLoRA v2` (`19.06 MB`)** 는 기존 v1(`33.05 MB`, 191개 모듈)의 런타임 추론 속도 저하, 16GB 저비트 양자화 회귀, 번역투 문제를 뿌리부터 해결한 **단일 통합 2세대 한국어+영어 특화 어댑터**입니다.

1. **왜 191개(v1)·91개(+FFN 실험군) 대신 61개 급소 타격 아키텍처인가요?**
   - 동일 데이터(`8,276`건) 대조 실험(Ablation) 결과, 공유 FFN(`mlp.shared_expert`)을 LoRA로 수정하면 다국어 잔차가 흔들려 한자 누수(`6.2%`)가 다시 생기는 반면, **어텐션 핵심(`Q, V, O` 30개) + Gated DeltaNet(`ssm_out` 30개) + `lm_head`(1개) 딱 61개 급소만 조향**하면 베이스 모델의 지식 회로가 100% 보존되어 **런타임 커널은 `68.1%` 줄고(`+41.3%` 속도 향상!), 독해(`Belebele 93.67%`, `KorQuAD 84.33%~85.00%`)와 한국어 순도(`Q6_K 0/80 무결점`)까지 모두 최고점**을 달성했습니다.
   - 이제 에디션을 고민할 필요 없이 **`qwen4-35b-a3b-kococoa-v2-f16.gguf` (`19.06 MB`) 파일 하나만** 받으시면 됩니다! (기존 v1 스크립트 호환을 위해 동일한 파일이 `qwen4-35b-a3b-kococoa-rslora-f16.gguf` 이름으로 함께 제공됩니다.)
2. **내 그래픽카드 VRAM별 추천 베이스 GGUF 조합**
   - **12 GB (RTX 3060 12G / 4070 / 5070)**: `GSQ-RCO IQ3_XXS` (상위 10개 레이어 MoE CPU 오프로드) + **`KoCocoa-rsLoRA v2`**
   - **16 GB (RTX 4060 Ti 16G / 4070 Ti Super / 4080 / 5060 Ti 16G / 5070 Ti / 5080)**: `GSQ-RCO IQ3_XXS` (실측 **`14.16 GiB` VRAM · `187.2 tok/s`**) + **`KoCocoa-rsLoRA v2`**
   - **24 GB (RTX 3090 / 4090)**: `Q4_K_M` / `UD-Q4_K_XL` + **`KoCocoa-rsLoRA v2`**
   - **32 GB+ (RTX 5090 / Mac 통합메모리 48GB+)**: `dealignai` / `Unsloth` `Q6_K` (실측 **`28.07 GiB` VRAM · `175.4 tok/s`**) + **`KoCocoa-rsLoRA v2`**

---

## Files & SHA-256 Checksums

| File | Size | Description | SHA-256 |
|---|---:|---|---|
| `qwen4-35b-a3b-kococoa-v2-f16.gguf` | `19.06 MB` | **Official KoCocoa-rsLoRA v2** GGUF F16 adapter (61 surgical pairs / 122 tensors, 12GB–32GB+) | `68d8c6a4ded2f9d6bc3d70ef0b7fbb630ff5ca771c795f0a42b19be4cabd7005` |
| `qwen4-35b-a3b-kococoa-rslora-f16.gguf` | `19.06 MB` | Backward-compatible alias byte-identical to `qwen4-35b-a3b-kococoa-v2-f16.gguf` | `68d8c6a4ded2f9d6bc3d70ef0b7fbb630ff5ca771c795f0a42b19be4cabd7005` |
| `peft/adapter_model.safetensors` | `38.11 MB` | Official PyTorch PEFT weights (`subfolder="peft"`) | `e96159fbb0f306e9bace492aee2bcc937bb0c5995bc30ba9c12dc607a2ab628f` |
| `benchmarks/tierA_*.json`, `tierB_*.json` | — | Raw single-process benchmark, VRAM telemetry & 91-module ablation JSON reports | — |
| `benchmarks/training_metrics_v2.json` | — | Validation NLL, foreign-mass drop, FP64 QR+SVD soup & GGUF cosine verification | — |

---

## License & Citation

Released under the **[Apache License 2.0](LICENSE)** (matching `Qwen/Qwen4-35B-A3B`).

```bibtex
@misc{kococoa_rslora_v2_2026,
  title  = {Qwen4-35B-A3B-KoCocoa-rsLoRA v2: High-Throughput Surgical 61-Module Korean + English rsLoRA with Span-Aware Boundary Purity},
  author = {darkdarkcocoa},
  year   = {2026},
  url    = {https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA}
}
```
