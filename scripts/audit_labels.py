#!/usr/bin/env python3
"""Label audit on the GPU box, before any training (review R3 + R4). CPU only.

footwear   For every POC source that labels footwear or gloves: the raw class list
           (raw name -> our class, box count) and a contact sheet of 100 boxes per
           source x raw class (10 x 10 grid of crops, jpg), plus sheets for raw
           classes nobody mapped yet. A person looks at the sheets at the GO gate
           and checks that every source means the same thing:
             safety_shoes = closed footwear, improper_footwear = open footwear or bare feet.
           -> runs/audit/class_list.{json,txt}, runs/audit/sheets/<source>__<raw>.jpg

helmet-iou SHEL5K and Hard Hat Workers hold the same photos. For the copies found
           in both (pHash distance <= 4) the helmet boxes are compared (mean IoU,
           coordinates scaled to the image size). If SHEL5K's `helmet` box is the hat
           only while HHW boxes the helmeted head, the IoU is low; then SHEL5K's
           `head_with_helmet` is used as `helmet` instead, IF it matches HHW better.
           The decision goes to data/class_map_overrides.yaml (the same effect as
           editing sources.yaml; convert_to_coco.py applies it) and SHEL5K must be
           converted again (the run does that).
           -> runs/audit/helmet_iou.json

  python scripts/audit_labels.py footwear --sources ultralytics_construction_ppe,hf_keremberke_ppe,...
  python scripts/audit_labels.py helmet-iou --a shel5k --b hard_hat_workers
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eaacs_ppe.coco import load_coco  # noqa: E402
from eaacs_ppe.config import load_classes  # noqa: E402

INTEREST = ["safety_shoes", "improper_footwear", "gloves", "no_gloves"]


def _h(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def sample_boxes(boxes: list[tuple[str, list[float]]], n: int) -> list[tuple[str, list[float]]]:
    """Stable pseudo-random sample of n boxes (the same on every rerun)."""
    return sorted(boxes, key=lambda b: _h(f"{b[0]}|{b[1]}"))[:n]


def contact_sheet(raw_root: Path, boxes: list[tuple[str, list[float]]], title: str, out: Path,
                  tile: int = 128, cols: int = 10, margin: float = 0.15) -> int:
    from PIL import Image, ImageDraw

    rows = max(1, -(-len(boxes) // cols))
    head = 24
    sheet = Image.new("RGB", (cols * tile, rows * tile + head), (40, 40, 40))
    ImageDraw.Draw(sheet).text((6, 5), title, fill=(255, 255, 255))
    by_file: dict[str, list[tuple[int, list[float]]]] = defaultdict(list)
    for k, (fn, b) in enumerate(boxes):
        by_file[fn].append((k, b))
    done = 0
    for fn, items in by_file.items():
        try:
            im = Image.open(raw_root / fn).convert("RGB")
        except Exception as e:  # unreadable file: leave the tile dark
            print(f"  cannot read {fn}: {e}")
            continue
        W, H = im.size
        for k, (x, y, w, h) in items:
            mx, my = w * margin, h * margin
            crop = im.crop((max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)))
            crop.thumbnail((tile - 4, tile - 4))
            r, c = divmod(k, cols)
            sheet.paste(crop, (c * tile + (tile - crop.width) // 2, head + r * tile + (tile - crop.height) // 2))
            done += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    return done


def cmd_footwear(args: argparse.Namespace) -> None:
    cc = load_classes()
    interest = {cc.name_to_id[n] for n in args.classes.split(",")}
    out = Path(args.out)
    raw_root = Path(args.raw_root)
    report: dict[str, dict] = {}
    lines = []
    for sid in [s for s in args.sources.split(",") if s]:
        f = Path(args.coco_dir) / f"{sid}.json"
        if not f.exists():
            report[sid] = {"missing": True}
            lines.append(f"{sid}: not converted (missing)")
            continue
        rep_f = Path(args.reports_dir) / f"{sid}.json"
        rep = json.loads(rep_f.read_text()) if rep_f.exists() else {}
        d = load_coco(f)
        files = {i["id"]: i["file_name"] for i in d["images"]}
        by_raw: dict[str, list] = defaultdict(list)
        target: dict[str, str] = {}
        for a in d["annotations"]:
            if a["category_id"] in interest and not a.get("pseudo"):
                raw = (a.get("attributes") or {}).get("raw_class", cc.id_to_name[a["category_id"]])
                by_raw[raw].append((files[a["image_id"]], a["bbox"]))
                target[raw] = cc.id_to_name[a["category_id"]]
        unknown = set(rep.get("unknown", {}))
        dropped_f = Path(args.reports_dir) / f"{sid}.dropped.json"
        if unknown and dropped_f.exists():
            for fn, raw, b in json.loads(dropped_f.read_text()):
                if raw in unknown:
                    by_raw[raw].append((fn, b))
                    target[raw] = "UNMAPPED"
        if not by_raw:
            continue
        report[sid] = {}
        lines.append(f"{sid}:")
        for raw in sorted(by_raw):
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)
            sheet = out / "sheets" / f"{sid}__{safe}.jpg"
            n = contact_sheet(raw_root, sample_boxes(by_raw[raw], args.n), f"{sid} | raw '{raw}' -> {target[raw]} "
                              f"| {len(by_raw[raw])} boxes, {min(args.n, len(by_raw[raw]))} shown", sheet)
            report[sid][raw] = {"target": target[raw], "boxes": len(by_raw[raw]), "sheet": str(sheet), "tiles": n}
            lines.append(f"  {raw:28s} -> {target[raw]:18s} {len(by_raw[raw]):7d} boxes   {sheet.name}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "class_list.json").write_text(json.dumps(report, indent=1))
    text = "\n".join([
        "Footwear / gloves class audit (review R3). Look at every sheet:",
        "  safety_shoes      must show CLOSED footwear (safety shoes, boots, any closed shoe)",
        "  improper_footwear must show OPEN footwear (chappal, sandal, slipper) or BARE feet",
        "  gloves / no_gloves must show gloved / bare hands",
        "A source whose meaning differs: fix its class_map (sources.yaml or data/class_map_overrides.yaml),",
        "then touch runs/RECHECK; or leave the source out by a written decision.", "", *lines])
    (out / "class_list.txt").write_text(text + "\n")
    print(text)


def iou(a: list[float], b: list[float]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = min(ax2, bx2) - max(a[0], b[0]), min(ay2, by2) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def mean_best_iou(pairs: list[tuple[list[list[float]], list[list[float]]]], min_iou: float = 0.1) -> tuple[float, int]:
    """Mean of the best IoU of each A box against the B boxes of the same photo (boxes in 0..1 units).

    A box whose best IoU is below min_iou is counted as unmatched (another object), not as 0.
    """
    vals = []
    for a_boxes, b_boxes in pairs:
        for a in a_boxes:
            best = max((iou(a, b) for b in b_boxes), default=0.0)
            if best >= min_iou:
                vals.append(best)
    return (sum(vals) / len(vals) if vals else float("nan")), len(vals)


def helmet_decision(iou_helmet: float, iou_hwh: float, n_pairs: int, threshold: float = 0.8,
                    min_pairs: int = 20) -> tuple[bool, str]:
    if n_pairs < min_pairs:
        return False, f"only {n_pairs} shared photos: no decision, keep the sources.yaml mapping"
    if iou_helmet != iou_helmet:  # NaN
        return False, "no matching helmet boxes: keep the mapping, check by hand"
    if iou_helmet >= threshold:
        return False, f"helmet boxes agree (mean IoU {iou_helmet:.2f} >= {threshold}): keep the mapping"
    if iou_hwh == iou_hwh and iou_hwh > iou_helmet:
        return True, (f"helmet boxes differ (mean IoU {iou_helmet:.2f} < {threshold}) and head_with_helmet matches "
                      f"better ({iou_hwh:.2f}): use head_with_helmet as helmet")
    return False, (f"helmet boxes differ (mean IoU {iou_helmet:.2f}) but head_with_helmet does not match better "
                   f"({iou_hwh:.2f}): keep the mapping, check by hand")


def _norm(b: list[float], w: float, h: float) -> list[float]:
    return [b[0] / w, b[1] / h, b[2] / w, b[3] / h]


def cmd_helmet_iou(args: argparse.Namespace) -> None:
    from merge_and_split import load_hashes, near_duplicate_clusters

    cc = load_classes()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fa, fb = Path(args.coco_dir) / f"{args.a}.json", Path(args.coco_dir) / f"{args.b}.json"
    if not fa.exists() or not fb.exists():
        res = {"skipped": f"{fa.name if not fa.exists() else fb.name} not converted", "remap": False}
        (out / "helmet_iou.json").write_text(json.dumps(res, indent=2))
        print("helmet-iou:", res["skipped"])
        return
    helmet = cc.name_to_id["helmet"]
    da, db = load_coco(fa), load_coco(fb)
    imgs = {i["file_name"]: i for i in da["images"] + db["images"]}
    hashes = load_hashes(list(imgs.values()), Path(args.raw_root), Path("data/cache/phash.json"))
    boxes: dict[str, list] = defaultdict(list)
    for d in (da, db):
        files = {i["id"]: i["file_name"] for i in d["images"]}
        for a in d["annotations"]:
            if a["category_id"] == helmet and not a.get("pseudo"):
                fn = files[a["image_id"]]
                boxes[fn].append(_norm(a["bbox"], imgs[fn]["width"], imgs[fn]["height"]))
    hwh: dict[str, list] = defaultdict(list)
    dropped_f = Path(args.reports_dir) / f"{args.a}.dropped.json"
    if dropped_f.exists():
        for fn, raw, b in json.loads(dropped_f.read_text()):
            if raw.lower() == args.alt_raw.lower() and fn in imgs:
                hwh[fn].append(_norm(b, imgs[fn]["width"], imgs[fn]["height"]))
    a_prefix, b_prefix = f"{args.a}/", f"{args.b}/"
    pairs = []
    for cluster in near_duplicate_clusters(hashes, 4):
        a_files = [f for f in cluster if f.startswith(a_prefix)]
        b_files = [f for f in cluster if f.startswith(b_prefix)]
        if a_files and b_files:
            pairs.append((a_files[0], b_files[0]))
    iou_h, n_h = mean_best_iou([(boxes[a], boxes[b]) for a, b in pairs])
    iou_alt, n_alt = mean_best_iou([(hwh[a], boxes[b]) for a, b in pairs])
    remap, why = helmet_decision(iou_h, iou_alt, len(pairs), args.threshold)
    res = {"shared_photos": len(pairs), "mean_iou_helmet": iou_h, "matched_helmet_boxes": n_h,
           f"mean_iou_{args.alt_raw}": iou_alt, f"matched_{args.alt_raw}_boxes": n_alt,
           "threshold": args.threshold, "remap": remap, "why": why}
    if remap:
        ov_path = Path(args.overrides)
        ov = yaml.safe_load(ov_path.read_text()) if ov_path.exists() else {}
        ov = ov or {}
        ov.setdefault(args.a, {}).update({"helmet": "drop", args.alt_raw: "helmet"})
        ov_path.parent.mkdir(parents=True, exist_ok=True)
        ov_path.write_text("# decided on the GPU box by scripts/audit_labels.py (review R4); applied by convert_to_coco.py\n"
                           + yaml.safe_dump(ov, sort_keys=True))
        res["overrides_file"] = str(ov_path)
    (out / "helmet_iou.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("footwear")
    f.add_argument("--sources", required=True)
    f.add_argument("--classes", default=",".join(INTEREST))
    f.add_argument("--n", type=int, default=100)
    h = sub.add_parser("helmet-iou")
    h.add_argument("--a", default="shel5k")
    h.add_argument("--b", default="hard_hat_workers")
    h.add_argument("--alt-raw", default="head_with_helmet")
    h.add_argument("--threshold", type=float, default=0.8)
    h.add_argument("--overrides", default="data/class_map_overrides.yaml")
    for p in (f, h):
        p.add_argument("--coco-dir", default="data/coco")
        p.add_argument("--reports-dir", default="data/coco_reports")
        p.add_argument("--raw-root", default="data/raw")
        p.add_argument("--out", default="runs/audit")
    args = ap.parse_args()
    {"footwear": cmd_footwear, "helmet-iou": cmd_helmet_iou}[args.cmd](args)


if __name__ == "__main__":
    main()
