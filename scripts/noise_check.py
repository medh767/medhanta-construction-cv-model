#!/usr/bin/env python3
"""Find noisy labels: drop bad images, and whole sources that are mostly bad.

Owner rule (Dec 2026): only good-quality, clean datasets go into the model.
This script measures label quality instead of guessing it.

TWO WAYS TO GET AN HONEST JUDGE
  a) Cross-validation (any class group, no trusted data needed):
     split the candidate images into K folds by site; train a quick model on
     the other folds, predict the held-out fold. A model never saw these labels,
     so where it confidently disagrees, the label is suspect.
  b) Trusted teacher (groups the clean core already covers: helmet, vest,
     gloves, footwear, eye, person): run the model trained on the clean core
     over the candidate images.

PER IMAGE, for each class of the group
  confirmed label   a labelled box the model also finds (same class, IoU >= 0.5,
                    score >= --low)
  unconfirmed label a labelled box the model does not find
  missing label     a confident model box (score >= --high) with no label of
                    that class nearby (IoU < 0.3)
  flagged image     >= --min-bad unconfirmed labels making up >= half its labels,
                    or >= --min-bad missing labels

PER SOURCE
  agreement = confirmed / labels, missing rate = missing / (labels + missing).
  verdict "drop" if agreement < --min-agreement or missing rate > --max-missing;
  else "keep" (its flagged images still go to flagged.json).

Usage (cross-validation, e.g. harness):
  python scripts/noise_check.py build --group harness --sources rf_body_harness,rf_harness_coo5d --k 2
  for i in 0 1; do python train/train_rfdetr.py --data data/noise/harness/fold$i \\
      --output runs/noise_harness_$i --variant medium --resolution 1024 --epochs 12; done
  python scripts/noise_check.py score --group harness \\
      --run data/noise/harness/fold0=runs/noise_harness_0/checkpoint_best_total.pth \\
      --run data/noise/harness/fold1=runs/noise_harness_1/checkpoint_best_total.pth
Usage (trusted teacher, e.g. vest from the clean-core model):
  python scripts/noise_check.py build --group vest --sources rf_siabar_workplace,hf_vincent_ppe --k 1
  python scripts/noise_check.py score --group vest --run data/noise/vest/all=runs/core_l/checkpoint_best_total.pth
Then (review R5: never remove a big share of a class unattended):
  python scripts/noise_check.py impact --base data/base --core <trusted ids> \
      --classes helmet,no_helmet,vest,safety_shoes,improper_footwear,gloves,no_gloves,person --max-drop 0.3
  -> data/noise/decision.json (sources to leave out, flagged lists, boxes lost per class).
     Exit code 3 when the verdicts would remove more than --max-drop of any class: the run
     stops and waits for a person to decide.
  python scripts/merge_and_split.py ... --exclude-sources <decision> --drop-list data/noise/<group>/flagged.json

Run settings (review R5): folds train at 1024 px (the product resolution: at 640 small shoes
and gloves are missed and good labels look "unconfirmed"); the core judge is gone.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eaacs_ppe.coco import load_coco, save_coco  # noqa: E402
from eaacs_ppe.config import load_classes  # noqa: E402
from eaacs_ppe.keypoints import box_iou, xywh_to_xyxy  # noqa: E402
from merge_and_split import _stable_hash, flat_name  # noqa: E402


def group_ids(group: str) -> dict[str, int]:
    cc = load_classes()
    if group not in cc.teacher_groups:
        raise SystemExit(f"unknown group {group!r}; choose from {list(cc.teacher_groups)}")
    return {n: cc.name_to_id[n] for n in cc.teacher_groups[group]}


# ---- build --------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> None:
    ids = group_ids(args.group)
    want = set(ids.values())
    cc = load_classes()
    cats = [c for c in cc.coco_categories() if c["id"] in want]
    raw_root = Path(args.raw_root).resolve()
    images, anns_of = [], {}
    for sid in [s for s in args.sources.split(",") if s]:
        f = Path(args.coco_dir) / f"{sid}.json"
        if not f.exists():
            print(f"{sid}: no {f} (convert it first); skipped")
            continue
        d = load_coco(f)
        by_img = defaultdict(list)
        for a in d["annotations"]:
            if a["category_id"] in want and not a.get("pseudo"):
                by_img[a["image_id"]].append(a)
        n = 0
        for img in d["images"]:
            if not want <= set(img.get("labelled_categories", [])):
                continue
            if args.commercial_only and img.get("commercial_use_ok") != "yes":
                continue
            images.append(img)
            anns_of[img["file_name"]] = by_img.get(img["id"], [])
            n += 1
        print(f"{sid}: {n} images labelled for group {args.group}")
    if not images:
        raise SystemExit("no candidate images")
    root = Path(args.work_dir) / args.group
    k = args.k
    fold_of = {img["file_name"]: _stable_hash(img["site_id"]) % max(k, 1) for img in images}

    def write(split_dir: Path, imgs: list[dict]) -> None:
        split_dir.mkdir(parents=True, exist_ok=True)
        d = {"info": {"description": f"noise check {args.group}"}, "licenses": [], "categories": cats,
             "images": [], "annotations": []}
        nid = 1
        for i, img in enumerate(imgs, start=1):
            name = flat_name(img["file_name"])
            dst = split_dir / name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(raw_root / img["file_name"], dst)
            d["images"].append(dict(img, id=i, file_name=name, orig_file_name=img["file_name"]))
            for a in anns_of[img["file_name"]]:
                d["annotations"].append(dict(a, id=nid, image_id=i))
                nid += 1
        save_coco(d, split_dir / "_annotations.coco.json")

    if k <= 1:
        write(root / "all" / "test", images)
        print(f"wrote {root / 'all'}/test ({len(images)} images) for a trusted-teacher score")
        return
    for i in range(k):
        held = [im for im in images if fold_of[im["file_name"]] == i]
        rest = [im for im in images if fold_of[im["file_name"]] != i]
        valid = [im for im in rest if _stable_hash("v" + im["site_id"]) % 10 == 0]
        if len(valid) < max(1, len(rest) // 20):  # few sites: fall back to every 10th image
            valid = sorted(rest, key=lambda im: _stable_hash(im["file_name"]))[: max(1, len(rest) // 10)]
        vnames = {im["file_name"] for im in valid}
        train = [im for im in rest if im["file_name"] not in vnames]
        base = root / f"fold{i}"
        write(base / "train", train)
        write(base / "valid", valid)
        write(base / "test", held)
        print(f"fold{i}: train {len(train)}, valid {len(valid)}, held-out {len(held)}")
    print("\nnext, for each fold i:\n  python train/train_rfdetr.py --data", root / "fold<i>",
          f"--output runs/noise_{args.group}_<i> --variant medium --resolution 1024 --epochs 12")


# ---- score --------------------------------------------------------------------

def judge_image(labels: list[tuple[int, list[float]]], preds: list[tuple[int, list[float], float]],
                low: float, high: float) -> dict[str, int]:
    """Compare one image's labels with model predictions. Boxes are xyxy."""
    confirmed = 0
    used = set()
    for cid, lb in labels:
        best, best_j = 0.0, None
        for j, (pc, pb, ps) in enumerate(preds):
            if j in used or pc != cid or ps < low:
                continue
            iou = box_iou(lb, pb)
            if iou > best:
                best, best_j = iou, j
        if best >= 0.5:
            confirmed += 1
            used.add(best_j)
    missing = 0
    for pc, pb, ps in preds:
        if ps < high:
            continue
        if all(lc != pc or box_iou(lb, pb) < 0.3 for lc, lb in labels):
            missing += 1
    return {"labels": len(labels), "confirmed": confirmed,
            "unconfirmed": len(labels) - confirmed, "missing": missing}


def is_flagged(r: dict[str, int], min_bad: int) -> bool:
    bad_labels = r["unconfirmed"] >= min_bad and r["unconfirmed"] * 2 >= r["labels"]
    return bad_labels or r["missing"] >= min_bad


def cmd_score(args: argparse.Namespace) -> None:
    from pseudo_label import _load_teacher, _predict

    ids = group_ids(args.group)
    per_source: dict[str, Counter] = defaultdict(Counter)
    flagged: list[str] = []
    for run in args.run:
        folder, weights = run.split("=", 1)
        test = Path(folder) / "test"
        d = load_coco(test / "_annotations.coco.json")
        by_img = defaultdict(list)
        for a in d["annotations"]:
            if not a.get("iscrowd"):
                by_img[a["image_id"]].append((a["category_id"], xywh_to_xyxy(a["bbox"])))
        model = _load_teacher(weights)
        for img in d["images"]:
            dets = _predict(model, test / img["file_name"], threshold=args.low)
            names = dets.data.get("class_name")
            preds = []
            for k in range(len(dets)):
                cid = ids.get(str(names[k]))
                if cid is not None:
                    preds.append((cid, [float(v) for v in dets.xyxy[k]], float(dets.confidence[k])))
            r = judge_image(by_img.get(img["id"], []), preds, args.low, args.high)
            src = per_source[img.get("source_id", "?")]
            src.update(r)
            src["images"] += 1
            if is_flagged(r, args.min_bad):
                src["flagged"] += 1
                flagged.append(img.get("orig_file_name", img["file_name"]))
        print(f"scored {folder} with {weights}")
    report = {}
    for sid, c in sorted(per_source.items()):
        agreement = c["confirmed"] / c["labels"] if c["labels"] else 0.0
        missing_rate = c["missing"] / (c["labels"] + c["missing"]) if (c["labels"] + c["missing"]) else 0.0
        verdict = "drop" if agreement < args.min_agreement or missing_rate > args.max_missing else "keep"
        report[sid] = {"images": c["images"], "labels": c["labels"], "agreement": round(agreement, 3),
                       "missing_rate": round(missing_rate, 3), "flagged_images": c["flagged"],
                       "verdict": verdict}
        print(f"  {sid:30s} agree {agreement:.2f}  missing {missing_rate:.2f}  "
              f"flagged {c['flagged']}/{c['images']}  -> {verdict}")
    out = Path(args.work_dir) / args.group
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "flagged.json").write_text(json.dumps(sorted(set(flagged))))
    drop = [s for s, r in report.items() if r["verdict"] == "drop"]
    print(f"\nwrote {out}/report.json and flagged.json ({len(set(flagged))} images)")
    if drop:
        print("sources to leave out: --exclude-sources " + ",".join(drop))


# ---- impact ---------------------------------------------------------------------

def noise_impact(images: list[dict], anns: list[dict], drop_sources: set[str], flagged: set[str],
                 class_ids: dict[str, int]) -> dict[str, dict]:
    """Human boxes per class that the noise verdicts would remove (whole sources + flagged images)."""
    gone = {i["id"] for i in images
            if i.get("source_id") in drop_sources or i.get("orig_file_name", i["file_name"]) in flagged}
    out = {}
    for name, cid in class_ids.items():
        boxes = [a for a in anns if a["category_id"] == cid and not a.get("iscrowd") and not a.get("pseudo")]
        removed = sum(1 for a in boxes if a["image_id"] in gone)
        out[name] = {"boxes": len(boxes), "removed": removed,
                     "share": round(removed / len(boxes), 4) if boxes else 0.0}
    return out


def cmd_impact(args: argparse.Namespace) -> None:
    cc = load_classes()
    core = {x for x in args.core.split(",") if x}
    work = Path(args.work_dir)
    drop_sources: set[str] = set()
    flagged: set[str] = set()
    drop_lists = []
    for r in sorted(work.glob("*/report.json")):
        drop_sources |= {sid for sid, v in json.loads(r.read_text()).items() if v["verdict"] == "drop"}
    for f in sorted(work.glob("*/flagged.json")):
        flagged |= set(json.loads(f.read_text()))
        drop_lists.append(str(f))
    drop_sources -= core  # trusted sets only lose their flagged images
    images, anns = [], []
    for split in ("train", "valid", "test"):
        d = load_coco(Path(args.base) / split / "_annotations.coco.json")
        off = len(images) and max(i["id"] for i in images)
        images += [dict(i, id=i["id"] + off) for i in d["images"]]
        anns += [dict(a, image_id=a["image_id"] + off) for a in d["annotations"]]
    names = [n for n in args.classes.split(",") if n]
    impact = noise_impact(images, anns, drop_sources, flagged, {n: cc.name_to_id[n] for n in names})
    over = [n for n, v in impact.items() if v["share"] > args.max_drop]
    decision = {"exclude_sources": sorted(drop_sources), "drop_lists": drop_lists,
                "flagged_images": len(flagged), "impact": impact, "max_drop": args.max_drop, "over_limit": over}
    (work / "decision.json").write_text(json.dumps(decision, indent=2))
    print(f"sources left out: {', '.join(sorted(drop_sources)) or 'none'}; flagged images: {len(flagged)}")
    print(f"{'class':20s} {'boxes':>7s} {'removed':>8s} {'share':>6s}")
    for n, v in impact.items():
        print(f"{n:20s} {v['boxes']:7d} {v['removed']:8d} {v['share']:6.1%}" + ("  OVER LIMIT" if n in over else ""))
    print("->", work / "decision.json")
    if over:
        print(f"!! noise verdicts would remove more than {args.max_drop:.0%} of: {', '.join(over)}")
        sys.exit(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--group", required=True)
    b.add_argument("--sources", required=True, help="comma list of source ids")
    b.add_argument("--k", type=int, default=2, help="folds; 1 = one set for a trusted teacher")
    b.add_argument("--commercial-only", action=argparse.BooleanOptionalAction, default=True)
    s = sub.add_parser("score")
    s.add_argument("--group", required=True)
    s.add_argument("--run", action="append", required=True, help="<folder>=<weights>; folder holds test/")
    s.add_argument("--low", type=float, default=0.3)
    s.add_argument("--high", type=float, default=0.6)
    s.add_argument("--min-bad", type=int, default=2)
    s.add_argument("--min-agreement", type=float, default=0.6)
    s.add_argument("--max-missing", type=float, default=0.2)
    m = sub.add_parser("impact", help="boxes the noise verdicts would remove, per class (R5 stop rule)")
    m.add_argument("--base", default="data/base", help="first merge (human labels, all splits)")
    m.add_argument("--core", default="", help="trusted source ids: never dropped whole")
    m.add_argument("--classes", required=True)
    m.add_argument("--max-drop", type=float, default=0.3)
    m.add_argument("--work-dir", default="data/noise")
    for p in (b, s):
        p.add_argument("--coco-dir", default="data/coco")
        p.add_argument("--raw-root", default="data/raw")
        p.add_argument("--work-dir", default="data/noise")
    args = ap.parse_args()
    {"build": cmd_build, "score": cmd_score, "impact": cmd_impact}[args.cmd](args)


if __name__ == "__main__":
    main()
