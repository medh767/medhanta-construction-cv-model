#!/usr/bin/env python3
"""Evaluate the model the way the plan judges it (section 12).

detector  per-class mAP@0.5 and mAP@0.5:0.95 (pycocotools) on a split made by
          merge_and_split.py (split by site/source, so this is "new site"
          accuracy). Fair to partial labels: class c is scored only on images
          whose source labels c (labelled_categories). Otherwise a correct vest
          box on a helmet-only image would count as a false positive.
          iscrowd=1 boxes are ignore regions. Sliced by image attributes.

persons   per-person item status vs. the person attributes of own labelled
          data (helmet_status ...). Main number: not_worn RECALL per item
          (violations caught). Target >= 0.90 for helmet and vest. Sliced by
          distance, clothing, lighting, site_type, source. Predictions come
          from infer/pipeline.py on the same images (jsonl, image mode).

  python eval/evaluate.py detector --gt data/merged/test/_annotations.coco.json \
      --weights runs/rfdetr_l_1024/checkpoint_best_total.pth --out runs/eval_rfdetr
  python eval/evaluate.py detector --gt ... --pred runs/dfine_test_results.json --out runs/eval_dfine
  python infer/pipeline.py --source data/merged/test --detector ... --crops-dir runs --out runs/test_workers.jsonl
  python eval/evaluate.py persons --gt data/merged/test/_annotations.coco.json \
      --pred runs/test_workers.jsonl --out runs/eval_persons
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.coco import load_coco  # noqa: E402
from eaacs_ppe.config import load_classes  # noqa: E402
from eaacs_ppe.keypoints import box_iou, xywh_to_xyxy  # noqa: E402

IMAGE_SLICES = ["source_id", "site_type", "lighting", "time_of_day", "camera_view", "weather", "region"]
PERSON_SLICES = ["distance", "clothing", "occlusion", "posture", "activity"]
STATUSES = ["worn", "not_worn", "not_visible"]


# ------------------------------------------------------------------ detector
def predict_rfdetr(gt: dict, img_dir: Path, weights: str, threshold: float = 0.01) -> list[dict]:
    from PIL import Image
    from rfdetr import RFDETR

    model = RFDETR.from_checkpoint(weights)
    name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
    res = []
    for img in gt["images"]:
        with Image.open(img_dir / img["file_name"]) as im:
            dets = model.predict(im.convert("RGB"), threshold=threshold)
        names = dets.data.get("class_name")
        for k in range(len(dets)):
            cid = name_to_id.get(str(names[k]))
            if cid is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in dets.xyxy[k])
            res.append({"image_id": img["id"], "category_id": cid, "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(dets.confidence[k])})
    return res


def coco_ap(gt_path: str, results: list[dict], cat_id: int, img_ids: list[int]) -> tuple[float, float, int]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(gt_path)
        res = [r for r in results if r["category_id"] == cat_id and r["image_id"] in set(img_ids)]
        n_gt = sum(1 for a in cg.loadAnns(cg.getAnnIds(imgIds=img_ids, catIds=[cat_id])) if not a.get("iscrowd"))
        if not res or n_gt == 0:
            return float("nan"), float("nan"), n_gt
        cd = cg.loadRes(res)
        ev = COCOeval(cg, cd, "bbox")
        ev.params.catIds = [cat_id]
        ev.params.imgIds = img_ids
        ev.params.maxDets = [1, 10, 300]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[1]), float(ev.stats[0]), n_gt  # AP50, AP50:95


def cmd_detector(args: argparse.Namespace) -> None:
    gt = load_coco(args.gt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.pred:
        results = json.loads(Path(args.pred).read_text())
    else:
        results = predict_rfdetr(gt, Path(args.gt).parent, args.weights)
        (out / "results.json").write_text(json.dumps(results))
    cats = [c for c in gt["categories"]]
    imgs = gt["images"]

    def table(subset: list[dict]) -> dict[str, Any]:
        rows = {}
        for c in cats:
            ids = [i["id"] for i in subset if c["id"] in set(i.get("labelled_categories", [])) or
                   not i.get("labelled_categories")]
            if not ids:
                continue
            ap50, ap, n = coco_ap(args.gt, results, c["id"], ids)
            rows[c["name"]] = {"AP50": round(ap50, 4), "AP50_95": round(ap, 4), "gt_boxes": n, "images": len(ids)}
        valid = [v for v in rows.values() if v["AP50"] == v["AP50"]]  # drop NaN
        rows["_mean"] = {"AP50": round(sum(v["AP50"] for v in valid) / max(1, len(valid)), 4),
                         "AP50_95": round(sum(v["AP50_95"] for v in valid) / max(1, len(valid)), 4)}
        return rows

    report: dict[str, Any] = {"all": table(imgs), "slices": {}}
    for key in args.slice_by:
        groups = defaultdict(list)
        for i in imgs:
            groups[str(i.get(key))].append(i)
        report["slices"][key] = {g: table(s) for g, s in groups.items() if len(s) >= args.min_slice}
    (out / "detector_report.json").write_text(json.dumps(report, indent=1))
    print(f"{'class':20s} {'AP50':>7s} {'AP50:95':>8s} {'boxes':>6s}")
    for k, v in report["all"].items():
        print(f"{k:20s} {v['AP50']:7.3f} {v['AP50_95']:8.3f} {v.get('gt_boxes', ''):>6}")
    print("->", out / "detector_report.json")


# ------------------------------------------------------------------ persons
def distance_bucket(h: float) -> str:
    return "near" if h > 300 else ("mid" if h >= 100 else "far")  # plan section 6


def cmd_persons(args: argparse.Namespace) -> None:
    cc = load_classes()
    gt = load_coco(args.gt)
    person_id = cc.name_to_id["person"]
    by_name = {i["file_name"]: i for i in gt["images"]}
    gt_persons = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] == person_id and not a.get("iscrowd"):
            gt_persons[a["image_id"]].append(a)
    preds = defaultdict(list)
    with open(args.pred, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            img = by_name.get(r.get("image"))
            if img is not None:
                preds[img["id"]].append(r)

    # rows: one per (gt person, item) with a labelled status
    rows = []
    missed_persons = 0
    for img in gt["images"]:
        used = set()
        for p in gt_persons.get(img["id"], []):
            attrs = p.get("attributes") or {}
            gbox = xywh_to_xyxy(p["bbox"])
            best, best_iou = None, args.iou
            for k, r in enumerate(preds.get(img["id"], [])):
                if k in used:
                    continue
                iou = box_iou(gbox, xywh_to_xyxy(r["bbox"]))
                if iou >= best_iou:
                    best, best_iou = k, iou
            if best is None:
                missed_persons += 1
            else:
                used.add(best)
            pred_items = preds[img["id"]][best]["items"] if best is not None else {}
            for item, icfg in cc.items.items():
                g = attrs.get(icfg["status_field"])
                if g not in STATUSES:
                    continue
                pst = pred_items.get(item, {}).get("status", "not_visible")  # missed person = not seen
                row = {"item": item, "gt": g, "pred": pst,
                       "distance": attrs.get("distance") or distance_bucket(p["bbox"][3])}
                for k in PERSON_SLICES[1:]:
                    row[k] = attrs.get(k)
                for k in IMAGE_SLICES:
                    row[k] = img.get(k)
                rows.append(row)

    def metrics(sub: list[dict]) -> dict[str, Any]:
        out = {}
        for item in cc.items:
            r = [x for x in sub if x["item"] == item]
            if not r:
                continue
            conf = {g: {p: 0 for p in STATUSES} for g in STATUSES}
            for x in r:
                conf[x["gt"]][x["pred"]] += 1
            gt_nw = sum(conf["not_worn"].values())
            pred_nw = sum(conf[g]["not_worn"] for g in STATUSES)
            tp = conf["not_worn"]["not_worn"]
            out[item] = {
                "not_worn_recall": round(tp / gt_nw, 4) if gt_nw else None,
                "not_worn_precision": round(tp / pred_nw, 4) if pred_nw else None,
                "gt_not_worn": gt_nw,
                "false_alarm_on_worn": conf["worn"]["not_worn"],
                "accuracy": round(sum(conf[s][s] for s in STATUSES) / len(r), 4),
                "confusion_gt_by_pred": conf,
            }
        return out

    report: dict[str, Any] = {"persons_missed": missed_persons, "all": metrics(rows), "slices": {}}
    for key in args.slice_by:
        groups = defaultdict(list)
        for x in rows:
            groups[str(x.get(key))].append(x)
        report["slices"][key] = {g: metrics(s) for g, s in groups.items() if len(s) >= args.min_slice}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "persons_report.json").write_text(json.dumps(report, indent=1))
    print(f"persons missed by the pipeline: {missed_persons}")
    print(f"{'item':10s} {'NW recall':>9s} {'NW prec':>8s} {'GT NW':>6s} {'false alarms':>12s}")
    for item, v in report["all"].items():
        target = " (target 0.90)" if item in ("helmet", "vest") else ""
        print(f"{item:10s} {str(v['not_worn_recall']):>9s} {str(v['not_worn_precision']):>8s} "
              f"{v['gt_not_worn']:6d} {v['false_alarm_on_worn']:12d}{target}")
    print("->", out / "persons_report.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detector")
    d.add_argument("--gt", required=True)
    g = d.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights", help="RF-DETR checkpoint to run on the gt images")
    g.add_argument("--pred", help="COCO results json from another detector (e.g. D-FINE)")
    d.add_argument("--out", default="runs/eval_detector")
    d.add_argument("--slice-by", nargs="*", default=["source_id", "site_type", "lighting"])
    d.add_argument("--min-slice", type=int, default=20)
    p = sub.add_parser("persons")
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True, help="infer/pipeline.py jsonl (image mode)")
    p.add_argument("--out", default="runs/eval_persons")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--slice-by", nargs="*", default=["distance", "clothing", "lighting", "site_type", "source_id"])
    p.add_argument("--min-slice", type=int, default=10)
    args = ap.parse_args()
    {"detector": cmd_detector, "persons": cmd_persons}[args.cmd](args)


if __name__ == "__main__":
    main()
