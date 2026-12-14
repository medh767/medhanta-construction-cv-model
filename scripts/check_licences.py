#!/usr/bin/env python3
"""Read the licence that came inside each downloaded dataset and record it.

Roboflow exports carry README.dataset.txt / README.roboflow.txt with a
"License: ..." line; other downloads carry a full LICENSE / LICENSE.txt text.
For every source marked `commercial_use_ok: unverified` in sources.yaml (and
every source named with --ids, even if marked true: the run re-reads the
Ultralytics zip), this reads the licence and writes
data/raw/<id>/LICENCE_CHECK.json. convert_to_coco.py then treats an
"unverified" source as commercial-OK only if the licence found is on the allow
list. Nothing is assumed: no licence found -> not OK. Any sign of a
non-commercial or copyleft licence (NC, AGPL, GPL) -> not OK.

  python scripts/check_licences.py                                   # all downloaded unverified sources
  python scripts/check_licences.py --ids ultralytics_construction_ppe   # re-check sources marked true too
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_sources  # noqa: E402

# licences that allow commercial use (credit needed for CC BY); matched on word boundaries (review O8:
# a plain substring test found "mit" inside "limited")
ALLOWED = [
    (re.compile(r"\bcc[\s\-]?by[\s\-]?4(\.0)?\b"), "CC-BY-4.0"),
    (re.compile(r"\battribution 4\.0 international\b"), "CC-BY-4.0"),  # full CC BY 4.0 legal text
    (re.compile(r"\bcreative commons attribution 4\.0\b(?![\s\-]*(non|share|no))"), "CC-BY-4.0"),
    (re.compile(r"\bpublic domain\b"), "Public-Domain"),
    (re.compile(r"\bcc0\b"), "CC0"),
    (re.compile(r"\bmit\b"), "MIT"),
    (re.compile(r"\bapache[\s\-]?(license[\s,]*)?(version[\s]*)?2(\.0)?\b"), "Apache-2.0"),
]
BLOCKED = re.compile(r"\bnc\b|non[\s\-]?commercial|\baffero\b|\bagpl|\bgnu general public\b|\bgpl\b|sharealike|share[\s\-]alike")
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
    t = " ".join(text.lower().split())
    if BLOCKED.search(t):
        return False, None
    for rx, short in ALLOWED:
        if rx.search(t):
            return True, short
    return False, None


def licence_files(folder: Path) -> list[Path]:
    return [f for f in sorted(folder.rglob("LICEN[CS]E*")) + sorted(folder.rglob("licen[cs]e*"))
            if f.is_file() and f.stat().st_size <= 500_000]


def folder_verdict(folder: Path) -> dict:
    """Licence of a download: the README "License:" line, else the full LICENSE text.

    Any LICENSE file that reads as non-commercial or copyleft makes the whole download not OK.
    """
    line = find_licence(folder)
    files = licence_files(folder)
    texts = {f.relative_to(folder).as_posix(): f.read_text(errors="ignore")[:20000] for f in files}
    blocked = [n for n, t in texts.items() if BLOCKED.search(" ".join(t.lower().split()))]
    ok, short = verdict(line)
    if not ok:
        for t in texts.values():
            ok, short = verdict(t)
            if ok:
                break
    if blocked:
        ok, short = False, None
    return {"found": line, "licence_files": sorted(texts), "blocked_files": blocked,
            "commercial_use_ok": ok, "licence_short": short}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--ids", default="", help="comma list: check these too, even if marked commercial_use_ok: true")
    args = ap.parse_args()
    raw = Path(args.raw_root)
    force = {s for s in args.ids.split(",") if s}
    for sid, s in load_sources().items():
        if not (raw / sid).is_dir() or (s.get("commercial_use_ok") != "unverified" and sid not in force):
            continue
        v = folder_verdict(raw / sid)
        (raw / sid / "LICENCE_CHECK.json").write_text(json.dumps({"id": sid, **v}, indent=2))
        what = v["found"] or (", ".join(v["licence_files"]) if v["licence_files"] else "no licence found")
        print(f"{sid:28s} {('OK  ' if v['commercial_use_ok'] else 'NO  ')} {what}"
              + (f"  BLOCKED by {v['blocked_files']}" if v["blocked_files"] else ""))


if __name__ == "__main__":
    main()
