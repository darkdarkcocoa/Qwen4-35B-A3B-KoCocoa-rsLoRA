#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Hardware-Tiered llama-server Launcher for Qwen4-35B-A3B + KoCocoa-rsLoRA v2
# Supports 12GB, 16GB, 24GB, and 32GB+ VRAM GPUs out of the box!
#
# Usage:
#   TIER=16gb ./scripts/run_vram_tiers.sh Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf downloads/qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf
#   TIER=32gb ./scripts/run_vram_tiers.sh Qwen4-35B-A3B-Q6_K.gguf downloads/qwen4-35b-a3b-kococoa-v2-full-f16.gguf

set -euo pipefail

TIER="${TIER:-16gb}"
BASE_GGUF="${1:?Please pass path to base Qwen4-35B-A3B GGUF as arg 1}"
DEFAULT_LORA="qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf"
if [[ "${TIER}" == "32gb" ]]; then
  DEFAULT_LORA="qwen4-35b-a3b-kococoa-v2-full-f16.gguf"
fi
LORA_GGUF="${2:-${DEFAULT_LORA}}"
PORT="${PORT:-8080}"

case "${TIER}" in
  12gb)
    # 12 GB VRAM GPUs (RTX 3060 12GB / 4070 12GB / 5070 12GB):
    # Keeps PLE on CPU + offloads top 10 layers' routed MoE experts to system RAM while keeping attention + KoCocoa-v2-Turbo on GPU.
    exec llama-server \
      -m "${BASE_GGUF}" \
      --lora "${LORA_GGUF}" \
      -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
      -ot "per_layer_token_embd\.weight=CPU,blk\.(3[0-9])\.ffn_.*_exps\.weight=CPU" \
      -c 8192 --jinja --port "${PORT}"
    ;;
  16gb)
    # 16 GB VRAM GPUs (RTX 4060 Ti 16GB / 4070 Ti Super / 4080 / 5060 Ti 16GB / 5070 Ti / 5080):
    # Verified ~14.15 GiB GPU VRAM with ISTA-DASLab GSQ-RCO IQ3_XXS + 16K Q8_0 KV cache!
    exec llama-server \
      -m "${BASE_GGUF}" \
      --lora "${LORA_GGUF}" \
      -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
      -ot "per_layer_token_embd\.weight=CPU" \
      -c 16384 --jinja --port "${PORT}"
    ;;
  24gb)
    # 24 GB VRAM GPUs (RTX 3090 / 4090 / L4):
    # Runs Q4_K_M / UD-Q4_K_XL / GSQ-RCO Q4_K_S entirely on GPU (PLE on CPU) with 32K Q8_0 KV cache!
    exec llama-server \
      -m "${BASE_GGUF}" \
      --lora "${LORA_GGUF}" \
      -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
      -ot "per_layer_token_embd\.weight=CPU" \
      -c 32768 --jinja --port "${PORT}"
    ;;
  32gb|*)
    # 32 GB+ VRAM GPUs (RTX 5090 32GB / RTX PRO 6000 / Mac Unified 48GB+):
    # Runs dealignai / Unsloth Q6_K flagship quant + KoCocoa-v2-Full at maximum fidelity & speed!
    exec llama-server \
      -m "${BASE_GGUF}" \
      --lora "${LORA_GGUF}" \
      -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
      -ot "per_layer_token_embd\.weight=CPU" \
      -c 32768 --jinja --port "${PORT}"
    ;;
esac
