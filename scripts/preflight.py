#!/usr/bin/env python3
"""Preflight (review R5): stop BEFORE any GPU training instead of training on less data.

Hard failures (exit 1):
  - a POC source is missing (not downloaded / not converted); --optional ones (SHEL5K, a manual
    Mendeley download) only give a warning and are named in the report
  - a POC source is not commercial-OK (its licence check said no, or nothing was found)
  - a POC source has raw classes with boxes that nobody mapped (data/coco_reports/<id>.json "unknown")
  - the licence inside a re-checked download (--licence-ids, default the Ultralytics zip) is not a
    commercial licence, or any LICENSE file in it reads non-commercial / AGPL / GPL
  - a POC class has fewer TRAIN boxes (human labels, first merge data/base) than its floor
    (--min-boxes, default improper_footwear=1500, gloves=2000)

Report: runs/preflight/preflight.{json,txt}: per-source x per-class box table, train/valid/test
boxes per class, licences found, Roboflow versions resolved at download (pin them in sources.yaml:
runs/preflight/roboflow_versions.json), warnings.

  python scripts/preflight.py --sources a,b,c --optional shel5k --keep-classes helmet,...
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eaacs_ppe.coco import load_coco  # noqa: E402
from eaacs_ppe.config import effective_labelled, load_classes, parse_source_classes  # noqa: E402

SPLITS = ("train", "valid", "test")


def check_sources(sources: list[str], optional: set[str], coco_dir: Path, reports_dir: Path,
                  raw_root: Path) -> tuple[list[str], list[str], dict]:
    """Missing / non-commercial / unmapped checks. Returns (failures, warnings, per-source info)."""
    fails, warns, info = [], [], {}
    for sid in sources:
        f = coco_dir / f"{sid}.json"
        if not f.exists():
            msg = f"{sid}: missing (not downloaded or not converted)"
            (warns if sid in optional else fails).append(msg + (" - optional, run continues without it"
                                                                 if sid in optional else ""))
            info[sid] = {"present": False}
            continue
        d = load_coco(f)
        ok = bool(d["images"]) and all(i.get("commercial_use_ok") == "yes" for i in d["images"][:200])
        lic_f = raw_root / sid / "LICENCE_CHECK.json"
        lic = json.loads(lic_f.read_text()) if lic_f.exists() else None
        if not d["images"]:
            fails.append(f"{sid}: converted file has no images")
        elif not ok:
            fails.append(f"{sid}: not commercial-OK (licence found: {(lic or {}).get('found') or 'none'})")
        rep_f = reports_dir / f"{sid}.json"
        rep = json.loads(rep_f.read_text()) if rep_f.exists() else {}
        unknown = rep.get("unknown", {})
        if unknown:
            fails.append(f"{sid}: raw classes nobody mapped: {unknown} (map them in sources.yaml / "
                         f"data/class_map_overrides.yaml, see runs/audit sheets)")
        if not rep_f.exists():
            fails.append(f"{sid}: no class report {rep_f} (convert again)")
        info[sid] = {"present": True, "images": len(d["images"]), "commercial_ok": ok, "licence_check": lic,
                     "raw_classes": rep.get("mapped", {}), "dropped": rep.get("dropped", {}), "unknown": unknown}
    return fails, warns, info


def check_licence_download(folder: Path) -> tuple[bool, dict]:
    from check_licences import folder_verdict

    if not folder.is_dir():
        return False, {"error": f"{folder} not found"}
    v = folder_verdict(folder)
    return bool(v["commercial_use_ok"]), v


def box_table(coco_dir: Path, sources: list[str], limits: dict[str, set[int]], keep: set[int],
              id_to_name: dict[int, str]) -> dict[str, dict[str, int]]:
    """Human boxes per source x class, after the probation and POC class limits."""
    table: dict[str, dict[str, int]] = {}
    for sid in sources:
        f = coco_dir / f"{sid}.json"
        if not f.exists():
            continue
        d = load_coco(f)
        lab = {i["id"]: effective_labelled(i, limits) for i in d["images"]}
        c: Counter = Counter()
        for a in d["annotations"]:
            cid = a["category_id"]
            if a.get("iscrowd") or a.get("pseudo") or cid not in lab.get(a["image_id"], set()):
                continue
            if keep and cid not in keep:
                continue
            c[id_to_name[cid]] += 1
        table[sid] = dict(sorted(c.items()))
    return table


def split_counts(base: Path, id_to_name: dict[int, str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for sp in SPLITS:
        p = base / sp / "_annotations.coco.json"
        if not p.exists():
            continue
        d = load_coco(p)
        c = Counter(id_to_name[a["category_id"]] for a in d["annotations"]
                    if not a.get("iscrowd") and not a.get("pseudo"))
        out[sp] = dict(sorted(c.items()))
        out[sp]["_images"] = len(d["images"])
    return out


def check_floors(train_counts: dict[str, int], floors: dict[str, int]) -> list[str]:
    return [f"{name}: {train_counts.get(name, 0)} train boxes < floor {floor}"
            for name, floor in floors.items() if train_counts.get(name, 0) < floor]


def check_split_share(report: dict, min_train: float = 0.70) -> tuple[list[str], str]:
    """Re-check B3: cross-source linking (pHash, transitive) may move whole groups to test.
    Returns (failures, one summary line) from data/base/split_report.json."""
    n = {sp: int((report.get(sp) or {}).get("images", 0)) for sp in SPLITS}
    total = sum(n.values())
    share = n["train"] / total if total else 0.0
    links = report.get("links")
    line = f"split images {n}, train share {share:.2f}, cross-source links {links}"
    fails = []
    if share < min_train:
        fails.append(f"train share {share:.2f} < {min_train:.2f}: cross-source linking moved too much "
                     f"({links}); rerun with a smaller link distance: LINK_DIST=8 (or 6) RECHECK=1 bash runpod/run_large.sh")
    return fails, line


def roboflow_versions(raw_root: Path, sources: list[str]) -> dict[str, dict]:
    out = {}
    for sid in sources:
        f = raw_root / sid / "SOURCE.json"
        if f.exists():
            s = json.loads(f.read_text())
            if "roboflow" in s:
                out[sid] = {"resolved": s["roboflow"], "version": s.get("roboflow_version"),
                            "requested": s.get("version_requested", "latest")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", required=True, help="comma list of POC source ids")
    ap.add_argument("--optional", default="", help="comma list: missing is only a warning (manual downloads)")
    ap.add_argument("--source-classes", default="")
    ap.add_argument("--keep-classes", default="")
    ap.add_argument("--min-boxes", default="improper_footwear=1500,gloves=2000")
    ap.add_argument("--licence-ids", default="ultralytics_construction_ppe",
                    help="downloads whose LICENSE / README is read again here, whatever sources.yaml says")
    ap.add_argument("--base", default="data/base")
    ap.add_argument("--min-train-share", type=float, default=0.70)
    ap.add_argument("--coco-dir", default="data/coco")
    ap.add_argument("--reports-dir", default="data/coco_reports")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--out", default="runs/preflight")
    args = ap.parse_args()

    cc = load_classes()
    sources = [s for s in args.sources.split(",") if s]
    optional = {s for s in args.optional.split(",") if s}
    limits = parse_source_classes(args.source_classes, cc.name_to_id)
    keep = {cc.name_to_id[n] for n in args.keep_classes.split(",") if n}
    floors = {k: int(v) for k, v in (x.split("=") for x in args.min_boxes.split(",") if x)}
    raw_root, coco_dir = Path(args.raw_root), Path(args.coco_dir)

    fails, warns, info = check_sources(sources, optional, coco_dir, Path(args.reports_dir), raw_root)
    licences = {}
    for sid in [s for s in args.licence_ids.split(",") if s]:
        if sid not in sources:
            continue
        ok, v = check_licence_download(raw_root / sid)
        licences[sid] = v
        if not ok:
            fails.append(f"{sid}: licence inside the download is not a commercial licence: "
                         f"{v.get('found') or v.get('licence_files') or v.get('error')}"
                         + (f" (blocked: {v['blocked_files']})" if v.get("blocked_files") else ""))
    table = box_table(coco_dir, sources, limits, keep, cc.id_to_name)
    splits = split_counts(Path(args.base), cc.id_to_name)
    if "train" not in splits:
        fails.append(f"no first merge at {args.base} (stage split)")
    else:
        fails += check_floors(splits["train"], floors)
    split_line = "no split_report.json"
    rep_f = Path(args.base) / "split_report.json"
    if rep_f.exists():
        f2, split_line = check_split_share(json.loads(rep_f.read_text()), args.min_train_share)
        fails += f2
    elif "train" in splits:
        fails.append(f"no {rep_f} (stage split)")
    versions = roboflow_versions(raw_root, sources)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "roboflow_versions.json").write_text(json.dumps(versions, indent=2))
    res = {"ok": not fails, "failures": fails, "warnings": warns, "floors": floors, "sources": info,
           "licences": licences, "boxes_per_source": table, "boxes_per_split": splits,
           "roboflow_versions": versions, "split": split_line}
    (out / "preflight.json").write_text(json.dumps(res, indent=1, default=str))
    classes = sorted({c for t in table.values() for c in t}, key=lambda n: cc.name_to_id[n])
    lines = ["PREFLIGHT " + ("OK" if not fails else "FAILED"), ""]
    lines += [f"FAIL  {f}" for f in fails] + [f"WARN  {w}" for w in warns]
    lines += ["", "Human boxes per source and class (after probation / POC limits):",
              f"{'source':32s}" + "".join(f"{c[:12]:>13s}" for c in classes)]
    for sid, row in table.items():
        lines.append(f"{sid:32s}" + "".join(f"{row.get(c, 0):13d}" for c in classes))
    lines += ["", "First merge (data/base), boxes per split:"]
    for sp, row in splits.items():
        lines.append(f"  {sp:6s} images {row.get('_images', 0):6d}  " +
                     "  ".join(f"{c} {n}" for c, n in row.items() if c != "_images"))
    lines += ["", split_line]
    lines += ["", "Floors (train boxes): " + ", ".join(f"{k} >= {v}" for k, v in floors.items())]
    for sid, v in licences.items():
        lines.append(f"Licence read from the {sid} download: {v.get('licence_short') or 'NOT OK'} "
                     f"(files {v.get('licence_files')}, line {v.get('found')!r})")
    for sid, v in versions.items():
        lines.append(f"Roboflow {sid}: version {v['version']} ({v['resolved']}); pin it in sources.yaml")
    text = "\n".join(lines) + "\n"
    (out / "preflight.txt").write_text(text)
    print(text)
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
