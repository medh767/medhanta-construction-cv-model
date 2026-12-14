#!/usr/bin/env python3
"""Teacher-student pseudo-labelling: fill the classes a source does not label.

THE PROBLEM
  Each public dataset labels only some of our classes. Hard Hat Workers boxes
  helmets but not vests; a vest in its images would be "background" when we
  train on the merged data, and the detector learns to ignore vests.

THE FIX (three steps, one teacher per class group, configs/classes.yaml
`teacher_groups`)
  1. teacher-data  For a group (e.g. "vest"), take only images whose source
                   labels EVERY class of the group, keep only those classes.
                   -> data/teacher/<group>/{train,valid,test}/
                   Then train the teacher with train/train_rfdetr.py (command
                   is printed).
  2. calibrate     Run the teacher on its own valid split and find, per class,
                   the lowest score whose precision is >= --target-precision
                   (default 0.95). -> runs/teacher_<group>/thresholds.json
  3. apply         Run the teacher on images whose source does NOT label the
                   group. Score >= high threshold -> pseudo box
                   (pseudo: true, score, teacher). Score between --low and the
                   high threshold -> ignore box (iscrowd: 1): RF-DETR drops it
                   from the targets, and merge_and_split.py --blank-ignore can
                   paint it grey, so the student is not punished either way.
                   -> data/coco/<source>.pseudo.json (merge_and_split loads it
                   after <source>.json, so it replaces it).

Run in POC (runpod/run_large.sh, review R1): teachers for helmet, vest,
footwear, gloves (RF-DETR Medium @1024, ~15 epochs); the person "teacher" is
the stock COCO RF-DETR Large checkpoint (Apache-2.0, no training: --weights
coco:large, calibrated on the person teacher-data valid split). Every
teacher-data merge reuses data/split_map.json, so a teacher never trains on a
student valid/test image. --exclude-sources keeps the probation sets out of the
helmet / vest teachers (owner rule: they count for footwear and gloves only),
--source-classes makes apply treat a probation set's other classes as
unlabelled (so its helmets get teacher boxes instead of being background).
The refinement round (review O5) runs calibrate + apply with the trained
student and --out-dir data/coco_refine.

Licence rule: teachers for the PRODUCT model must be trained on
commercial_use_ok data only (--commercial-only, default on). A teacher trained
on SH17 (CC BY-NC-SA) would carry its licence into the pseudo labels.

TODO (after the first real run):
  - TODO: test-time augmentation (flip + 2 scales) for the teacher; keep boxes
    found in >= 2 of 3 views. Raises pseudo-label precision a lot.
  - TODO: two teachers (RF-DETR + D-FINE) and keep boxes both agree on (WBF).
  - TODO: spot-check 100 pseudo boxes per class by hand before the student run;
    write the measured precision into runs/teacher_<group>/audit.json.
  - TODO: second round: retrain teachers on the student's labels (noisy-student).

Usage:
  python scripts/pseudo_label.py teacher-data --group vest
  python train/train_rfdetr.py --data data/teacher/vest --output runs/teacher_vest --variant medium --resolution 1024 --epochs 20
  python scripts/pseudo_label.py calibrate --group vest --weights runs/teacher_vest/checkpoint_best_total.pth
  python scripts/pseudo_label.py apply --group vest --weights runs/teacher_vest/checkpoint_best_total.pth
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.coco import load_coco, save_coco  # noqa: E402
from eaacs_ppe.config import effective_labelled, load_classes, parse_source_classes  # noqa: E402
from eaacs_ppe.keypoints import box_iou, xywh_to_xyxy, xyxy_to_xywh  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def group_ids(group: str) -> dict[str, int]:
    cc = load_classes()
    if group not in cc.teacher_groups:
        raise SystemExit(f"unknown group {group!r}; choose from {list(cc.teacher_groups)}")
    return {n: cc.name_to_id[n] for n in cc.teacher_groups[group]}


def source_files(coco_dir: Path, pseudo_dir: Path | None = None) -> list[Path]:
    """Base converted files (not *.pseudo.json); the pseudo copy in pseudo_dir (default coco_dir) if it exists."""
    pseudo_dir = pseudo_dir or coco_dir
    out = []
    for f in sorted(coco_dir.glob("*.json")):
        if f.name.endswith(".pseudo.json"):
            continue
        pf = pseudo_dir / (f.stem + ".pseudo.json")
        out.append(pf if pf.exists() else f)
    return out


def thresholds_path(args: argparse.Namespace) -> Path:
    if getattr(args, "thresholds", None):
        return Path(args.thresholds)
    if args.weights.startswith("coco:"):
        raise SystemExit("--weights coco:<size> needs --thresholds <file>")
    return Path(args.weights).parent / "thresholds.json"


def cmd_teacher_data(args: argparse.Namespace) -> None:
    ids = group_ids(args.group)
    want = set(ids.values())
    coco_dir = Path(args.coco_dir)
    work = Path(args.work_dir) / args.group
    work.mkdir(parents=True, exist_ok=True)
    for old in work.glob("_in_*.json"):
        old.unlink()
    exclude = {x for x in args.exclude_sources.split(",") if x}
    filtered = []
    for f in source_files(coco_dir):
        d = load_coco(f)
        imgs = [i for i in d["images"]
                if want <= set(i.get("labelled_categories", []))
                and i.get("source_id") not in exclude
                and (not args.commercial_only or i.get("commercial_use_ok") == "yes")]
        if not imgs:
            continue
        keep = {i["id"] for i in imgs}
        anns = [a for a in d["annotations"]
                if a["image_id"] in keep and a["category_id"] in want and not a.get("pseudo")]
        out = dict(d, images=imgs, annotations=anns,
                   categories=[c for c in d["categories"] if c["id"] in want])
        p = work / f"_in_{f.stem.replace('.pseudo', '')}.json"
        save_coco(out, p)
        filtered.append(p)
        print(f"{f.name}: {len(imgs)} images, {len(anns)} boxes for group {args.group}")
    if not filtered:
        raise SystemExit("no source labels this whole group; add a source or split the group")
    cmd = [sys.executable, str(REPO / "scripts/merge_and_split.py"), "--inputs", *map(str, filtered),
           "--raw-root", args.raw_root, "--out", str(work)]
    if args.split_map:
        cmd += ["--split-map", args.split_map]
    for dl in args.drop_list:
        cmd += ["--drop-list", dl]
    subprocess.run(cmd, check=True)
    # merge_and_split writes every category; keep only the group's (the teacher's label space)
    for split in ("train", "valid", "test"):
        p = work / split / "_annotations.coco.json"
        d = load_coco(p)
        d["categories"] = [c for c in d["categories"] if c["id"] in want]
        save_coco(d, p)
    print("\nnext: python train/train_rfdetr.py --data", work, "--output runs/teacher_" + args.group,
          "--variant medium --resolution 1024 --epochs 20")


def _predict(model, path: Path, threshold: float):
    from PIL import Image

    with Image.open(path) as im:
        return model.predict(im.convert("RGB"), threshold=threshold)


def _load_teacher(weights: str):
    """A trained checkpoint, or "coco:<size>" for the stock COCO RF-DETR (Apache-2.0) as the person teacher."""
    import rfdetr

    if weights.startswith("coco:"):
        size = weights.split(":", 1)[1].lower()
        model = getattr(rfdetr, {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
                                 "large": "RFDETRLarge"}[size])()
    else:
        model = rfdetr.RFDETR.from_checkpoint(weights, trust_checkpoint=True)  # our own run output
    try:
        model.optimize_for_inference()
    except Exception:  # optional speed-up; not available on every device
        pass
    return model


def cmd_calibrate(args: argparse.Namespace) -> None:
    ids = group_ids(args.group)
    work = Path(args.work_dir) / args.group / "valid"
    d = load_coco(work / "_annotations.coco.json")
    model = _load_teacher(args.weights)
    gts: dict[int, list] = defaultdict(list)
    for a in d["annotations"]:
        if not a.get("iscrowd"):
            gts[a["image_id"]].append(a)
    per_class: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    n_gt: dict[str, int] = defaultdict(int)
    id_to_name = {v: k for k, v in ids.items()}
    for img in d["images"][: args.max_images or None]:
        dets = _predict(model, work / img["file_name"], threshold=args.low)
        names = dets.data.get("class_name")
        used = set()
        for k in range(len(dets)):
            cname = str(names[k])
            if cname not in ids:
                continue
            box = tuple(float(v) for v in dets.xyxy[k])
            best, best_iou = None, 0.5
            for a in gts[img["id"]]:
                if a["id"] in used or id_to_name.get(a["category_id"]) != cname:
                    continue
                iou = box_iou(box, xywh_to_xyxy(a["bbox"]))
                if iou >= best_iou:
                    best, best_iou = a, iou
            if best is not None:
                used.add(best["id"])
            per_class[cname].append((float(dets.confidence[k]), best is not None))
        for a in gts[img["id"]]:
            n_gt[id_to_name[a["category_id"]]] += 1
    thresholds = {}
    for cname in ids:
        preds = sorted(per_class[cname], key=lambda t: -t[0])
        tp = 0
        thr = 0.99
        for i, (score, ok) in enumerate(preds, start=1):
            tp += ok
            if tp / i >= args.target_precision:
                thr = score  # lowest score so far that keeps precision on target
        recall = sum(ok for s, ok in preds if s >= thr) / max(1, n_gt[cname])
        thresholds[cname] = {"high": round(max(thr, args.low + 0.05), 3), "recall_at_high": round(recall, 3)}
    out = thresholds_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(thresholds, indent=2))
    print(json.dumps(thresholds, indent=2), "\n->", out)


def cmd_apply(args: argparse.Namespace) -> None:
    ids = group_ids(args.group)
    want = set(ids.values())
    thr_file = thresholds_path(args)
    if thr_file.exists():
        high = {k: v["high"] for k, v in json.loads(thr_file.read_text()).items()}
    else:
        print(f"no {thr_file}; using --high {args.high} for every class (run calibrate first)")
        high = dict.fromkeys(ids, args.high)
    model = _load_teacher(args.weights)
    raw_root = Path(args.raw_root)
    limits = parse_source_classes(args.source_classes, load_classes().name_to_id)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.coco_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in source_files(Path(args.coco_dir), out_dir):
        d = load_coco(f)
        if args.only_sources and d["images"] and d["images"][0].get("source_id") not in args.only_sources:
            continue
        targets = [i for i in d["images"] if not want <= effective_labelled(i, limits)]
        if args.max_images:
            targets = targets[: args.max_images]  # smoke stage only
        if not targets:
            continue
        next_id = max((a["id"] for a in d["annotations"]), default=0) + 1
        by_img = defaultdict(list)
        img_by_id = {i["id"]: i for i in d["images"]}
        for a in d["annotations"]:
            # existing boxes that count: pseudo boxes, and human boxes of classes the image really labels
            if a.get("pseudo") or a["category_id"] in effective_labelled(img_by_id[a["image_id"]], limits):
                by_img[a["image_id"]].append(a)
        added = ignored = 0
        for img in targets:
            dets = _predict(model, raw_root / img["file_name"], threshold=args.low)
            names = dets.data.get("class_name")
            missing = want - effective_labelled(img, limits)
            for k in range(len(dets)):
                cname = str(names[k])
                cid = ids.get(cname)
                if cid is None or cid not in missing:
                    continue
                box = tuple(float(v) for v in dets.xyxy[k])
                if any(box_iou(box, xywh_to_xyxy(a["bbox"])) > 0.5 and a["category_id"] == cid
                       for a in by_img[img["id"]]):
                    continue  # already there (e.g. from an earlier run)
                score = float(dets.confidence[k])
                is_pseudo = score >= high[cname]
                ann = {"id": next_id, "image_id": img["id"], "category_id": cid,
                       "bbox": [round(v, 2) for v in xyxy_to_xywh(box)],
                       "area": round((box[2] - box[0]) * (box[3] - box[1]), 2),
                       "iscrowd": 0 if is_pseudo else 1, "attributes": {},
                       "pseudo": True, "score": round(score, 4), "teacher": args.group}
                d["annotations"].append(ann)
                by_img[img["id"]].append(ann)
                next_id += 1
                added += is_pseudo
                ignored += not is_pseudo
            img["pseudo_labelled_categories"] = sorted(set(img.get("pseudo_labelled_categories", [])) | missing)
        out = out_dir / (f.name if f.name.endswith(".pseudo.json") else f.stem + ".pseudo.json")
        save_coco(d, out)
        print(f"{f.name}: {len(targets)} images, +{added} pseudo boxes, +{ignored} ignore boxes -> {out.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--group", required=True)
    common.add_argument("--coco-dir", default="data/coco")
    common.add_argument("--raw-root", default="data/raw")
    common.add_argument("--work-dir", default="data/teacher")
    p = sub.add_parser("teacher-data", parents=[common])
    p.add_argument("--commercial-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--exclude-sources", default="", help="comma list of source ids kept out of this teacher")
    p.add_argument("--drop-list", action="append", default=[], help="noise_check flagged.json; repeatable")
    p.add_argument("--split-map", default=None, help="data/split_map.json: same splits as the student")
    p = sub.add_parser("calibrate", parents=[common])
    p.add_argument("--weights", required=True, help="checkpoint, or coco:large for the stock COCO model")
    p.add_argument("--thresholds", default=None, help="output json (default: next to the weights)")
    p.add_argument("--target-precision", type=float, default=0.95)
    p.add_argument("--low", type=float, default=0.3)
    p.add_argument("--max-images", type=int, default=0, help="smoke stage: only the first N valid images")
    p = sub.add_parser("apply", parents=[common])
    p.add_argument("--weights", required=True)
    p.add_argument("--high", type=float, default=0.7, help="used only when thresholds.json is missing")
    p.add_argument("--low", type=float, default=0.3, help="below this: nothing; between low and high: ignore box")
    p.add_argument("--only-sources", nargs="*", help="limit to these source ids")
    p.add_argument("--thresholds", default=None, help="thresholds json (default: next to the weights)")
    p.add_argument("--source-classes", default="",
                   help="probation limits as in merge_and_split.py: other classes count as unlabelled")
    p.add_argument("--out-dir", default=None,
                   help="write <id>.pseudo.json here (default --coco-dir); reads an earlier one from here")
    p.add_argument("--max-images", type=int, default=0, help="smoke stage: only the first N target images per source")
    args = ap.parse_args()
    {"teacher-data": cmd_teacher_data, "calibrate": cmd_calibrate, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
