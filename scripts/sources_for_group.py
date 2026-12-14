#!/usr/bin/env python3
"""Print the converted, commercial-OK source ids that label a whole class group.

  python scripts/sources_for_group.py --group harness            # comma list
  python scripts/sources_for_group.py --group vest --exclude a,b
Reads data/coco/<id>.json (after convert_to_coco.py, so the licence check counts).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_classes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", required=True)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--coco-dir", default="data/coco")
    args = ap.parse_args()
    cc = load_classes()
    want = {cc.name_to_id[n] for n in cc.teacher_groups[args.group]}
    skip = {s for s in args.exclude.split(",") if s}
    out = []
    for f in sorted(Path(args.coco_dir).glob("*.json")):
        if f.name.endswith(".pseudo.json") or f.stem in skip:
            continue
        d = json.loads(f.read_text())
        imgs = d.get("images", [])
        if any(want <= set(i.get("labelled_categories", [])) and i.get("commercial_use_ok") == "yes"
               for i in imgs[:50]):
            out.append(f.stem)
    print(",".join(out))


if __name__ == "__main__":
    main()
