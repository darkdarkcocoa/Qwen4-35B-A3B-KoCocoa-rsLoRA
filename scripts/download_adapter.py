#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download Qwen4-35B-A3B-KoCocoa-rsLoRA v2 (Full-91 / Turbo-61 GGUF F16 or PEFT) from Hugging Face Hub."""
from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA"

EDITION_MAP = {
    "full": {
        "gguf": "qwen4-35b-a3b-kococoa-v2-full-f16.gguf",
        "peft": "peft/*",
        "desc": "KoCocoa-v2-Full (91 projections / 25.22 MB GGUF F16 — Flagship Max Intelligence)",
    },
    "turbo": {
        "gguf": "qwen4-35b-a3b-kococoa-v2-turbo-f16.gguf",
        "peft": "peft-turbo/*",
        "desc": "KoCocoa-v2-Turbo (61 projections / 19.06 MB GGUF F16 — 12GB-24GB Low-VRAM & Max Speed)",
    },
    "legacy-alias": {
        "gguf": "qwen4-35b-a3b-kococoa-rslora-f16.gguf",
        "peft": "peft-turbo/*",
        "desc": "Backward-compatible default filename (points to recommended v2-Turbo)",
    },
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--edition",
        choices=["full", "turbo", "both", "legacy-alias"],
        default="both",
        help="Which v2 edition to download (`both` downloads Full-91 + Turbo-61)",
    )
    ap.add_argument("--format", choices=["gguf", "peft", "all"], default="gguf", help="Which format to download")
    ap.add_argument("--out-dir", type=Path, default=Path("./downloads"), help="Local output directory")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    targets = ["full", "turbo"] if args.edition == "both" else [args.edition]
    for ed in targets:
        spec = EDITION_MAP[ed]
        print(f"[{ed.upper()}] {spec['desc']}")
        if args.format in ("gguf", "all"):
            p = hf_hub_download(repo_id=REPO_ID, filename=spec["gguf"], local_dir=str(args.out_dir))
            print(f"  [OK] Downloaded GGUF F16 -> {p}")
        if args.format in ("peft", "all"):
            sub = spec["peft"].split("/")[0]
            p = snapshot_download(repo_id=REPO_ID, allow_patterns=[spec["peft"]], local_dir=str(args.out_dir))
            print(f"  [OK] Downloaded PEFT adapter -> {Path(p) / sub}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
