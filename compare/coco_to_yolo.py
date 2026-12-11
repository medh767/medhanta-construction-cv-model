"""Turn a merged COCO split folder (data/core/{train,valid,test}) into the YOLO layout.

Images are symlinked, not copied. Category ids 1..N become YOLO classes 0..N-1.
Comparison use only (see compare/README.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coco", required=True, help="folder with train/ valid/ test/ COCO splits")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    coco, out = Path(args.coco).resolve(), Path(args.out).resolve()
    names = None
    for split in ("train", "valid", "test"):
        d = json.loads((coco / split / "_annotations.coco.json").read_text())
        cats = sorted(d["categories"], key=lambda c: c["id"])
        if names is None:
            names = [c["name"] for c in cats]
        idx = {c["id"]: i for i, c in enumerate(cats)}
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        boxes: dict[int, list[str]] = {}
        for a in d["annotations"]:
            if a.get("iscrowd"):
                continue
            boxes.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            src = coco / split / im["file_name"]
            link = out / "images" / split / im["file_name"]
            if not link.exists():
                link.symlink_to(src)
            W, H = im["width"], im["height"]
            lines = []
            for a in boxes.get(im["id"], []):
                x, y, w, h = a["bbox"]
                if w <= 0 or h <= 0:
                    continue
                cx, cy = min(max((x + w / 2) / W, 0), 1), min(max((y + h / 2) / H, 0), 1)
                lines.append(f"{idx[a['category_id']]} {cx:.6f} {cy:.6f} {min(w / W, 1):.6f} {min(h / H, 1):.6f}")
            (out / "labels" / split / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines))
        print(f"{split}: {len(d['images'])} images")
    yaml = [f"path: {out}", "train: images/train", "val: images/valid", "test: images/test", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    print(f"wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
