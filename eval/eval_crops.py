#!/usr/bin/env python3
"""Score the feet / hands crop classifiers (review O2), alone and inside the per-person decision.

Rows come from scripts/make_crops.py (labels per person and item, derived from the boxes,
pseudo boxes and status hints of the split). For the TEST split:
  classifier   per item: accuracy, not_worn recall / precision, 3x3 confusion (crop level)
  per person   the decision of eaacs_ppe.fusion.decide_item for every person with a worn /
               not_worn label, three ways:
                 detector only     (detector boxes of the item inside the region)
                 crop only         (argmax of the classifier)
                 detector + crop   (the two-stage product path)
               not_worn recall / precision, false alarms on worn people, needs-check share.

  python eval/eval_crops.py --region feet --weights runs/crops_feet/best.pt \\
      --gt data/clean/test/_annotations.coco.json --det runs/final/test/results.json --out runs/final/crops_feet.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import NOT_VISIBLE, NOT_WORN, WORN, load_classes  # noqa: E402
from eaacs_ppe.fusion import ItemEvidence, decide_item  # noqa: E402
from eaacs_ppe.keypoints import box_ioa  # noqa: E402

STATUS = [WORN, NOT_WORN, NOT_VISIBLE]


def decision_metrics(pairs: list[tuple[int, str]]) -> dict:
    """pairs: (gt 0 worn / 1 not_worn, predicted status). not_visible predictions = needs a person to check."""
    gt_nw = sum(1 for g, _ in pairs if g == 1)
    gt_w = sum(1 for g, _ in pairs if g == 0)
    tp = sum(1 for g, p in pairs if g == 1 and p == NOT_WORN)
    pred_nw = sum(1 for _, p in pairs if p == NOT_WORN)
    return {"persons": len(pairs), "gt_not_worn": gt_nw,
            "not_worn_recall": round(tp / gt_nw, 4) if gt_nw else None,
            "not_worn_precision": round(tp / pred_nw, 4) if pred_nw else None,
            "false_alarm_on_worn": sum(1 for g, p in pairs if g == 0 and p == NOT_WORN),
            "worn_recall": round(sum(1 for g, p in pairs if g == 0 and p == WORN) / gt_w, 4) if gt_w else None,
            "needs_check_share": round(sum(1 for _, p in pairs if p == NOT_VISIBLE) / len(pairs), 4) if pairs else None}


def detector_evidence(dets: list[dict], region: list[float], pos_id: int, neg_id: int | None) -> tuple[float, float]:
    pos = neg = 0.0
    for d in dets:
        x, y, w, h = d["bbox"]
        if box_ioa((x, y, x + w, y + h), tuple(region)) < 0.5:
            continue
        if d["category_id"] == pos_id:
            pos = max(pos, d["score"])
        elif neg_id is not None and d["category_id"] == neg_id:
            neg = max(neg, d["score"])
    return pos, neg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", required=True, choices=["feet", "hands", "head", "torso"])
    ap.add_argument("--crops", default="data/crops")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--gt", required=True, help="split json the detector results belong to")
    ap.add_argument("--det", required=True, help="detector COCO results on that split (evaluate.py detector)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from timm.data import create_transform

    from eaacs_ppe.crop_model import load_checkpoint

    cc = load_classes()
    rows = [json.loads(x) for x in open(Path(args.crops) / args.region / "labels.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["split"] == args.split]
    model, ckpt = load_checkpoint(args.weights, args.device)
    tf = create_transform(**ckpt["data_cfg"], is_training=False)
    items = ckpt["items"]
    probs: list[dict[str, list[float]]] = []
    with torch.no_grad():
        for k in range(0, len(rows), 64):
            batch = rows[k:k + 64]
            x = torch.stack([tf(Image.open(Path(args.crops) / r["path"]).convert("RGB")) for r in batch]).to(args.device)
            out = model(x)
            for j in range(len(batch)):
                probs.append({it: torch.softmax(out[it][j].float(), 0).cpu().tolist() for it in items})

    dets_by_img: dict[int, list[dict]] = defaultdict(list)
    for d in json.loads(Path(args.det).read_text()):
        dets_by_img[d["image_id"]].append(d)
    report: dict = {"region": args.region, "weights": args.weights, "split": args.split, "rows": len(rows),
                    "backbone": ckpt.get("backbone"), "items": {}}
    for it in items:
        icfg = cc.items[it]
        pos_id = cc.name_to_id[icfg["positive"]]
        neg_id = cc.name_to_id[icfg["negative"]] if icfg.get("negative") else None
        conf = [[0] * 3 for _ in range(3)]
        persons: dict[tuple, dict] = {}
        for r, pr in zip(rows, probs):
            g = int(r["labels"].get(it, -1))
            if g >= 0:
                conf[g][max(range(3), key=lambda c: pr[it][c])] += 1
            key = (r["image_id"], r.get("person", 0))
            # several crops of one person (two hands in pose mode): keep the most "not worn" one
            if key not in persons or pr[it][1] > persons[key]["p"][1]:
                persons[key] = {"g": g, "p": pr[it], "r": r}
        tp = conf[1][1]
        crop_level = {"confusion_gt_by_pred": conf, "n": sum(map(sum, conf)),
                      "accuracy": round(sum(conf[c][c] for c in range(3)) / max(1, sum(map(sum, conf))), 4),
                      "not_worn_recall": round(tp / max(1, sum(conf[1])), 4),
                      "not_worn_precision": round(tp / max(1, sum(conf[c][1] for c in range(3))), 4)}
        det_only, crop_only, both = [], [], []
        for v in persons.values():
            if v["g"] not in (0, 1):
                continue
            r = v["r"]
            pos, neg = detector_evidence(dets_by_img.get(r["image_id"], []), r["region_box"], pos_id, neg_id)
            vis = float(r.get("visibility", 1.0))
            ph = float(r.get("person_h", 200))
            det_only.append((v["g"], decide_item(it, ItemEvidence(pos, neg, None, vis), ph, neg_id is not None)[0]))
            both.append((v["g"], decide_item(it, ItemEvidence(pos, neg, tuple(v["p"]), vis), ph, neg_id is not None)[0]))
            crop_only.append((v["g"], STATUS[max(range(3), key=lambda c: v["p"][c])]))
        report["items"][it] = {"classifier": crop_level, "per_person": {
            "detector_only": decision_metrics(det_only), "crop_only": decision_metrics(crop_only),
            "detector_plus_crop": decision_metrics(both)}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    for it, v in report["items"].items():
        print(f"{it}: classifier acc {v['classifier']['accuracy']}  not_worn R {v['classifier']['not_worn_recall']} "
              f"P {v['classifier']['not_worn_precision']}")
        for k, m in v["per_person"].items():
            print(f"   {k:20s} persons {m['persons']:5d}  not_worn R {m['not_worn_recall']}  P {m['not_worn_precision']}"
                  f"  false alarms {m['false_alarm_on_worn']}  needs check {m['needs_check_share']}")
    print("->", args.out)


if __name__ == "__main__":
    main()
