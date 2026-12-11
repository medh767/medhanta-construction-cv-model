"""Score a YOLO model with pycocotools on one merged COCO split (same numbers RF-DETR reports).

Comparison use only (see compare/README.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO

    gt_path = Path(args.coco) / args.split / "_annotations.coco.json"
    gt = COCO(str(gt_path))
    cat_ids = sorted(gt.getCatIds())
    model = YOLO(args.weights)
    dets = []
    for im in gt.dataset["images"]:
        r = model.predict(str(Path(args.coco) / args.split / im["file_name"]), imgsz=args.imgsz,
                          conf=0.001, max_det=300, verbose=False)[0]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            dets.append({"image_id": im["id"], "category_id": cat_ids[int(c)],
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    out = Path(args.weights).parent / f"coco_dets_{args.split}.json"
    out.write_text(json.dumps(dets))
    ev = COCOeval(gt, gt.loadRes(str(out)), "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    print(f"mAP50_95 {ev.stats[0]:.3f}  mAP50 {ev.stats[1]:.3f}")
    for k, cid in enumerate(cat_ids):
        p = ev.eval["precision"][0, :, k, 0, 2]  # IoU .50, all areas, maxDets 100
        p = p[p > -1]
        if p.size:
            print(f"  {gt.cats[cid]['name']:18s} AP50 {p.mean():.3f}")


if __name__ == "__main__":
    main()
