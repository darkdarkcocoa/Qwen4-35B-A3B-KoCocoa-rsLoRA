#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-GGUF (IQ3_XXS ~14 GB, fits 16 GB VRAM)
# with KoCocoa-rsLoRA (191/191 tensor-schema compatible, requires --ple).
set -euo pipefail

GSQ_GGUF="${1:-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf}"
LORA_GGUF="${2:-qwen4-35b-a3b-kococoa-rslora-f16.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "${GSQ_GGUF}" \
  --ple \
  --lora "${LORA_GGUF}" \
  -ngl 99 \
  -c 16384 \
  --jinja \
  --port "${PORT}"
