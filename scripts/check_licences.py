#!/usr/bin/env python3
"""Read the licence that came inside each downloaded dataset and record it.

Roboflow exports carry README.dataset.txt / README.roboflow.txt with a
"License: ..." line. For every source marked `commercial_use_ok: unverified` in
sources.yaml, this reads that line and writes data/raw/<id>/LICENCE_CHECK.json.
convert_to_coco.py then treats the source as commercial-OK only if the licence
found is on the allow list. Nothing is assumed: no licence line -> not OK.

  python scripts/check_licences.py            # all downloaded unverified sources
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_sources  # noqa: E402

ALLOWED = {  # licences that allow commercial use (credit needed for CC BY)
    "cc by 4.0": "CC-BY-4.0", "cc-by-4.0": "CC-BY-4.0", "cc by 4": "CC-BY-4.0",
    "public domain": "Public-Domain", "cc0": "CC0", "cc0 1.0": "CC0", "mit": "MIT",
    "apache 2.0": "Apache-2.0", "apache-2.0": "Apache-2.0",
}
LINE = re.compile(r"licen[cs]e\s*[:=]\s*(.+)", re.I)


def find_licence(folder: Path) -> str | None:
    for f in sorted(folder.rglob("README*")) + sorted(folder.rglob("LICENSE*")):
        if not f.is_file() or f.stat().st_size > 200_000:
            continue
        for line in f.read_text(errors="ignore").splitlines():
            m = LINE.search(line)
            if m:
                return m.group(1).strip().strip("*`").strip()
    return None


def verdict(text: str | None) -> tuple[bool, str | None]:
    if not text:
        return False, None
    t = text.lower()
    if "nc" in re.split(r"[\s\-]+", t) or "non-commercial" in t or "noncommercial" in t:
        return False, None
    for k, short in ALLOWED.items():
        if k in t:
            return True, short
    return False, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default="data/raw")
    args = ap.parse_args()
    raw = Path(args.raw_root)
    for sid, s in load_sources().items():
        if s.get("commercial_use_ok") != "unverified" or not (raw / sid).is_dir():
            continue
        text = find_licence(raw / sid)
        ok, short = verdict(text)
        (raw / sid / "LICENCE_CHECK.json").write_text(json.dumps(
            {"id": sid, "found": text, "commercial_use_ok": ok, "licence_short": short}, indent=2))
        print(f"{sid:28s} {('OK  ' if ok else 'NO  ')} {text or 'no licence line found'}")


if __name__ == "__main__":
    main()
