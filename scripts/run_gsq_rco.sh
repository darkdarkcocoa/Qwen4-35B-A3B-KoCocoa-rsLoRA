#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-GGUF (IQ3_XXS ~14.15 GiB GPU VRAM, fits 16 GB GPUs!)
# with KoCocoa-rsLoRA v2-Turbo (19.06 MB, 61 projections) or v2-Full (25.22 MB, 91 projections).
set -euo pipefail

GSQ_GGUF="${1:-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
LORA_GGUF="${2:-qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "${GSQ_GGUF}" \
  --lora "${LORA_GGUF}" \
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
  -ot "per_layer_token_embd\.weight=CPU" \
  -c 16384 \
  --jinja \
  --port "${PORT}"
