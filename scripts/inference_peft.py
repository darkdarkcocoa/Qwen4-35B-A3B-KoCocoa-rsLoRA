#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quick PyTorch Transformers + PEFT inference example for Qwen4-35B-A3B-KoCocoa-rsLoRA v2 (Full-91 or Turbo-61)."""
from __future__ import annotations

import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE = "Qwen/Qwen4-35B-A3B"
DEFAULT_ADAPTER = "darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=DEFAULT_BASE, help="Base Qwen4-35B-A3B model ID or local path")
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Hugging Face repo ID or local PEFT directory")
    ap.add_argument(
        "--edition",
        choices=["full", "turbo"],
        default="full",
        help="v2 edition (`full` -> subfolder 'peft', `turbo` -> subfolder 'peft-turbo')",
    )
    ap.add_argument("--subfolder", default=None, help="Override subfolder inside HF repo (empty string for local dir)")
    ap.add_argument("--prompt", default="로컬 MoE 모델에서 한국어 출력 품질과 추론 속도를 동시에 높이는 핵심 기법을 자연스러운 한국어로 설명해 줘.")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args()

    sub = args.subfolder if args.subfolder is not None else ("peft" if args.edition == "full" else "peft-turbo")

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    peft_kwargs = {"subfolder": sub} if sub else {}
    model = PeftModel.from_pretrained(base, args.adapter, **peft_kwargs)
    model.eval()

    messages = [{"role": "user", "content": args.prompt}]
    inputs = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, temperature=0.7, top_p=0.95)
    print(tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
