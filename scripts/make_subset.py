#!/usr/bin/env python3
"""Small copy of a merged dataset for the smoke stage (review R9): N images, same split shares.

  python scripts/make_subset.py --src data/base --out data/smoke --n 300
Images are symlinks to the originals; the split of every image is the one it has in --src.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/base")
    ap.add_argument("--out", default="data/smoke")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    args = ap.parse_args()
    ratios = [float(x) for x in args.ratios.split(",")]
    for split, r in zip(("train", "valid", "test"), ratios):
        src = Path(args.src) / split
        d = json.loads((src / "_annotations.coco.json").read_text())
        n = max(1, round(args.n * r))
        imgs = sorted(d["images"], key=lambda i: hashlib.sha1(i["file_name"].encode()).hexdigest())[:n]
        keep = {i["id"] for i in imgs}
        out = Path(args.out) / split
        out.mkdir(parents=True, exist_ok=True)
        for i in imgs:
            link = out / i["file_name"]
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink((src / i["file_name"]).resolve(), link)
        d = dict(d, images=imgs, annotations=[a for a in d["annotations"] if a["image_id"] in keep])
        (out / "_annotations.coco.json").write_text(json.dumps(d))
        print(f"{split}: {len(imgs)} images")


if __name__ == "__main__":
    main()
