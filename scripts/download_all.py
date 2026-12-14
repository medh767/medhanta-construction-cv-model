#!/usr/bin/env python3
"""Download every enabled source in configs/sources.yaml (run on RunPod, not on the demo server).

  python scripts/download_all.py                   # sources with use: product (default)
  python scripts/download_all.py --use product trial
  python scripts/download_all.py --only hf_keremberke_hardhat ultralytics_construction_ppe
  python scripts/download_all.py --list            # table, no download

Sources that need a browser (method: manual) are listed at the end: download
them by hand (README "What the owner must download himself") and unpack into
data/raw/<id>/. They do not count as failures (the run reports them).

Exit code 1 (review R5) when any chosen download failed or its key is missing:
a wrong Roboflow / Kaggle key must stop the run, not train without the data.
--allow-missing-keys restores the old "skip with a message".
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_sources  # noqa: E402

HERE = Path(__file__).resolve().parent
NEEDS = {"roboflow": ["ROBOFLOW_API_KEY"], "kaggle": ["KAGGLE_USERNAME", "KAGGLE_KEY"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--use", nargs="+", default=["product"], help="product / trial / no")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="download again even if data/raw/<id> exists")
    ap.add_argument("--allow-missing-keys", action="store_true", help="skip keyed sources without keys (exit 0)")
    args = ap.parse_args()

    sources = load_sources()
    chosen = [s for s in sources.values()
              if (s["id"] in args.only if args.only else s.get("use") in args.use)]
    if args.list:
        for s in chosen:
            print(f"{s['id']:34s} {s['download']['method']:9s} {str(s.get('commercial_use_ok')):10s} "
                  f"{s.get('use'):8s} {s.get('size', '?')}")
        return
    manual, skipped, failed = [], [], []
    for s in chosen:
        sid, method = s["id"], s["download"]["method"]
        if (Path(args.raw_root) / sid / "SOURCE.json").exists() and not args.force:
            print(f"{sid}: already downloaded")
            continue
        if method == "manual":
            manual.append(s)
            continue
        missing = [e for e in NEEDS.get(method, []) if not os.environ.get(e)]
        if method == "kaggle" and os.environ.get("KAGGLE_API_TOKEN"):
            missing = []  # new-style Kaggle API token replaces the legacy username + key
        if missing:
            skipped.append((sid, missing))
            continue
        print(f"== {sid} ({method})")
        if method == "hf":
            cmd = [sys.executable, str(HERE / "download_hf.py"), "--source", sid, "--raw-root", args.raw_root]
        elif method == "roboflow":
            cmd = [sys.executable, str(HERE / "download_roboflow.py"), "--source", sid, "--raw-root", args.raw_root]
        elif method == "kaggle":
            cmd = ["bash", str(HERE / "download_kaggle.sh"), sid, s["download"]["slug"], args.raw_root]
        elif method in ("url", "gdrive"):
            cmd = [sys.executable, str(HERE / "download_url.py"), "--source", sid, "--raw-root", args.raw_root]
        else:
            print(f"{sid}: unknown method {method}")
            failed.append(sid)
            continue
        r = subprocess.run(cmd)
        if r.returncode != 0 or not (Path(args.raw_root) / sid / "SOURCE.json").exists():
            print(f"{sid}: FAILED (exit {r.returncode}); continuing with the others")
            failed.append(sid)
    for sid, missing in skipped:
        print(f"{'skipped' if args.allow_missing_keys else 'FAILED'} {sid}: set {', '.join(missing)}")
        if not args.allow_missing_keys:
            failed.append(sid)
    if manual:
        print("\nDownload these by hand into data/raw/<id>/ (browser needed):")
        for s in manual:
            print(f"  {s['id']}: {s['download'].get('page', s.get('url'))}")
    if failed:
        print(f"\nDOWNLOAD FAILED for: {', '.join(failed)} (fix keys / network, then run again)")
        sys.exit(1)


if __name__ == "__main__":
    main()
