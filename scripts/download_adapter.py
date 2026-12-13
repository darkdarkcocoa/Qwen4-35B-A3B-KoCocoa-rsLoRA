#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download Qwen4-35B-A3B-KoCocoa-rsLoRA (GGUF F16 or PEFT) from Hugging Face Hub."""
import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA"
GGUF_FILE = "qwen4-35b-a3b-kococoa-rslora-f16.gguf"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--format", choices=["gguf", "peft", "all"], default="gguf", help="Which format to download")
    ap.add_argument("--out-dir", type=Path, default=Path("./downloads"), help="Local output directory")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.format in ("gguf", "all"):
        p = hf_hub_download(repo_id=REPO_ID, filename=GGUF_FILE, local_dir=str(args.out_dir))
        print(f"[OK] Downloaded GGUF F16 LoRA -> {p}")
    if args.format in ("peft", "all"):
        p = snapshot_download(repo_id=REPO_ID, allow_patterns=["peft/*"], local_dir=str(args.out_dir))
        print(f"[OK] Downloaded PEFT adapter -> {Path(p) / 'peft'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
