#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run any standard Qwen4-35B-A3B GGUF with KoCocoa-rsLoRA (33.05 MB standalone, scale=1.0).
set -euo pipefail

BASE_GGUF="${1:-Qwen4-35B-A3B-Q4_K_XL.gguf}"
LORA_GGUF="${2:-qwen4-35b-a3b-kococoa-rslora-f16.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "${BASE_GGUF}" \
  --lora "${LORA_GGUF}" \
  -ngl 99 \
  -c 32768 \
  --jinja \
  --port "${PORT}"
