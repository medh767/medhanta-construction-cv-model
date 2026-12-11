#!/usr/bin/env python3
"""Download a Hugging Face dataset source into data/raw/<id>/ and unpack it.

sources.yaml:
  download: {method: hf, repo: keremberke/hard-hat-detection, allow: ["data/train.zip", ...]}
HF_TOKEN is used only if set (needed for gated sets; none of ours are gated).

  python scripts/download_hf.py --source hf_keremberke_hardhat
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_sources  # noqa: E402
from eaacs_ppe.download import extract_all, write_provenance  # noqa: E402


def download(source: dict, raw_root: Path) -> Path:
    from huggingface_hub import snapshot_download

    dl = source["download"]
    dest = raw_root / source["id"]
    dest.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=dl["repo"],
        repo_type="dataset",
        revision=dl.get("revision"),
        allow_patterns=dl.get("allow"),
        local_dir=dest,
        token=os.environ.get("HF_TOKEN") or None,
    )
    extract_all(Path(path))
    write_provenance(dest, source, {"hf_repo": dl["repo"], "revision": dl.get("revision", "main")})
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, action="append")
    ap.add_argument("--raw-root", default="data/raw")
    args = ap.parse_args()
    sources = load_sources()
    for sid in args.source:
        s = sources[sid]
        assert s["download"]["method"] == "hf", f"{sid} is not an HF source"
        print(f"{sid}: downloading {s['download']['repo']}")
        print(f"{sid}: done -> {download(s, Path(args.raw_root))}")


if __name__ == "__main__":
    main()
