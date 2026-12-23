#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run any standard Qwen4-35B-A3B GGUF with KoCocoa-rsLoRA v2 (Full-91 25.22 MB or Turbo-61 19.06 MB, scale=1.0).
set -euo pipefail

BASE_GGUF="${1:-Qwen4-35B-A3B-Q4_K_XL.gguf}"
LORA_GGUF="${2:-qwen4-35b-a3b-kococoa-v2-full-f16.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "${BASE_GGUF}" \
  --lora "${LORA_GGUF}" \
  -ngl 999 -fa on -np 1 -ctk q8_0 -ctv q8_0 --lazy-mode off \
  -ot "per_layer_token_embd\.weight=CPU" \
  -c 32768 \
  --jinja \
  --port "${PORT}"
