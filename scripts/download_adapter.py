#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download Qwen4-35B-A3B-KoCocoa-rsLoRA v2 (19.06 MB GGUF F16 or PyTorch PEFT) from Hugging Face Hub."""
from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA"
GGUF_V2 = "qwen4-35b-a3b-kococoa-v2-f16.gguf"
GGUF_LEGACY_ALIAS = "qwen4-35b-a3b-kococoa-rslora-f16.gguf"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--format", choices=["gguf", "peft", "all"], default="gguf", help="Which format to download")
    ap.add_argument("--legacy-name", action="store_true", help="Download using backward-compatible v1 filename alias")
    ap.add_argument("--out-dir", type=Path, default=Path("./downloads"), help="Local output directory")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    target_gguf = GGUF_LEGACY_ALIAS if args.legacy_name else GGUF_V2
    print(f"[KoCocoa-rsLoRA v2] 61 surgical projections / 122 GGUF tensors (19.06 MB F16)")
    if args.format in ("gguf", "all"):
        p = hf_hub_download(repo_id=REPO_ID, filename=target_gguf, local_dir=str(args.out_dir))
        print(f"  [OK] Downloaded GGUF F16 -> {p}")
    if args.format in ("peft", "all"):
        p = snapshot_download(repo_id=REPO_ID, allow_patterns=["peft/*"], local_dir=str(args.out_dir))
        print(f"  [OK] Downloaded PEFT adapter -> {Path(p) / 'peft'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
