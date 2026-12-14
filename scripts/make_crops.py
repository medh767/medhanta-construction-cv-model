#!/usr/bin/env python3
"""Build the Stage C crop dataset: body-part crops + per-item status labels.

For every person in data/merged/<split>/_annotations.coco.json:
  1. person box: the labelled person box; images without person boxes get
     persons from RTMDet (rtmlib, ONNX)
  2. 17 keypoints from RTMPose-l (rtmlib, ONNX), cached in data/cache/
  3. head / torso / hands / feet crops from the keypoints (eaacs_ppe.keypoints)
  4. label per item: 0 worn, 1 not_worn, 2 not_visible, -1 unknown (ignored)
       a) person attribute <item>_status (own data, labelled to the schema)
       b) status hint box on the person (e.g. "NO-Safety Vest")
       c) positive item box inside the region -> worn; negative box -> not_worn
       d) source labels the item exhaustively, part clearly visible, worker big
          enough, and no box -> not_worn (only for items without a negative class)
       e) part keypoints not visible -> not_visible
       otherwise -1
Output: data/crops/<region>/<split>/*.jpg and data/crops/<region>/labels.jsonl
(each row also keeps image_id, person box, region box and visibility, so
eval/eval_crops.py can score the per-person decision with the detector).

--mode box (default since 14 Dec 2026, review O2): no pose model. The single
standing worker at the gate is cut from the person box (labelled or pseudo person
boxes in data/clean): feet = bottom fifth of the box, hands = the band from 30% to
80% of the height. This avoids the open RTMPose body7 weights licence question.
--mode pose keeps the RTMPose keypoint crops (steps 1-3 above).
Repeated train copies (merge --repeat-classes) are skipped.

  python scripts/make_crops.py --merged data/clean --mode box --regions feet hands
  python scripts/make_crops.py --merged data/merged --mode pose --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.coco import load_coco  # noqa: E402
from eaacs_ppe.config import load_classes  # noqa: E402
from eaacs_ppe.fusion import ITEM_VIS_PART  # noqa: E402
from eaacs_ppe.keypoints import box_ioa, part_visibility, region_boxes, xywh_to_xyxy  # noqa: E402

RTMDET_PERSON = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                 "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.zip")
RTMPOSE_L = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
             "rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.zip")
STATUS_IDX = {"worn": 0, "not_worn": 1, "not_visible": 2}
PARTS = ("head", "eyes", "ears", "nose_mouth", "torso", "hands", "feet")


def box_regions(pbox: tuple[float, float, float, float], W: int, H: int) -> tuple[dict, dict]:
    """Feet and hands regions from the person box alone (standing worker), and part visibility.

    Feet count as not visible when the person box is cut by the bottom of the image.
    """
    x1, y1, x2, y2 = pbox
    w, h = x2 - x1, y2 - y1

    def clip(a, b, c, d):  # noqa: ANN001
        return (max(0.0, a), max(0.0, b), min(float(W), c), min(float(H), d))

    regions = {"feet": [clip(x1 - 0.1 * w, y1 + 0.8 * h, x2 + 0.1 * w, y2 + 0.05 * h)],
               "hands": [clip(x1 - 0.15 * w, y1 + 0.3 * h, x2 + 0.15 * w, y1 + 0.8 * h)]}
    vis = dict.fromkeys(PARTS, 1.0)
    vis["feet"] = 0.0 if y2 >= H - 2 else 1.0
    return regions, vis


class Pose:
    def __init__(self, device: str, backend: str = "onnxruntime"):
        from rtmlib import RTMDet, RTMPose

        self.det = RTMDet(onnx_model=RTMDET_PERSON, model_input_size=(640, 640), backend=backend, device=device)
        self.pose = RTMPose(onnx_model=RTMPOSE_L, model_input_size=(288, 384), backend=backend, device=device)

    def persons(self, img_bgr):
        return [list(map(float, b)) for b in self.det(img_bgr)]

    def keypoints(self, img_bgr, boxes_xyxy):
        if not boxes_xyxy:
            return [], []
        k, s = self.pose(img_bgr, bboxes=boxes_xyxy)
        return k.tolist(), s.tolist()


def label_person(item: str, cfg: dict, person: dict | None, pbox, regions, vis, img, anns, cc, hints) -> int:
    # a) own data status
    if person is not None:
        st = (person.get("attributes") or {}).get(cfg["status_field"])
        if st in STATUS_IDX:
            return STATUS_IDX[st]
    # b) status hints that sit on this person
    for h in hints:
        if h["item"] == item and box_ioa(xywh_to_xyxy(h["bbox"]), pbox) >= 0.6:
            return STATUS_IDX[h["status"]]
    # c) item boxes in the region
    pos_id = cc.name_to_id[cfg["positive"]]
    neg_id = cc.name_to_id[cfg["negative"]] if cfg.get("negative") else None
    region_list = regions.get(cfg["region"], [])
    for a in anns:
        if a.get("iscrowd"):
            continue
        b = xywh_to_xyxy(a["bbox"])
        if any(box_ioa(b, r) >= 0.5 for r in region_list):
            if a["category_id"] == pos_id:
                return 0
            if neg_id is not None and a["category_id"] == neg_id:
                return 1
    part_vis = vis[ITEM_VIS_PART[item]]
    # e) part not visible
    if part_vis < 0.2 or not region_list:
        return 2
    # d) exhaustive labels + clearly visible + big enough -> not worn
    labelled = set(img.get("labelled_categories", [])) | set(img.get("pseudo_labelled_categories", []))
    person_h = pbox[3] - pbox[1]
    if neg_id is None and pos_id in labelled and part_vis >= 0.5 and person_h >= 100:
        return 1
    return -1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", default="data/merged")
    ap.add_argument("--out", default="data/crops")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--min-person-px", type=int, default=40)
    ap.add_argument("--crop-px", type=int, default=448, help="long side of saved crops")
    ap.add_argument("--mode", default="box", choices=["box", "pose"])
    ap.add_argument("--regions", nargs="+", default=None, help="default: all (pose) / feet hands (box)")
    args = ap.parse_args()

    import cv2

    cc = load_classes()
    person_id = cc.name_to_id["person"]
    pose = Pose(args.device) if args.mode == "pose" else None
    region_names = args.regions or (["feet", "hands"] if args.mode == "box" else list(cc.regions))
    out = Path(args.out)
    writers = {}
    for r in region_names:
        for split in args.splits:
            (out / r / split).mkdir(parents=True, exist_ok=True)
        writers[r] = open(out / r / "labels.jsonl", "w", encoding="utf-8")  # rebuilt from scratch each run
    counts: dict[str, Counter] = {r: Counter() for r in region_names}
    for split in args.splits:
        d = load_coco(Path(args.merged) / split / "_annotations.coco.json")
        by_img: dict[int, list] = {}
        for a in d["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for img in d["images"]:
            if img.get("repeat_of"):
                continue  # O3 repeat copy: same photo again
            path = Path(args.merged) / split / img["file_name"]
            im = cv2.imread(str(path))
            if im is None:
                continue
            H, W = im.shape[:2]
            anns = by_img.get(img["id"], [])
            gt_persons = [a for a in anns if a["category_id"] == person_id and not a.get("iscrowd")]
            if gt_persons:
                pboxes = [list(xywh_to_xyxy(a["bbox"])) for a in gt_persons]
            elif pose is not None:
                pboxes = pose.persons(im)
                gt_persons = [None] * len(pboxes)
            else:
                continue  # box mode needs a (labelled or pseudo) person box
            pboxes_kept = [(b, p) for b, p in zip(pboxes, gt_persons) if b[3] - b[1] >= args.min_person_px]
            if not pboxes_kept:
                continue
            if pose is not None:
                kpts, scores = pose.keypoints(im, [b for b, _ in pboxes_kept])
            else:
                kpts = scores = [None] * len(pboxes_kept)
            for pi, ((pbox, person), kp, sc) in enumerate(zip(pboxes_kept, kpts, scores)):
                if pose is not None:
                    regions = region_boxes(tuple(pbox), kp, sc, W, H)
                    vis = part_visibility(sc)
                else:
                    regions, vis = box_regions(tuple(pbox), W, H)
                for rname in region_names:
                    rcfg = cc.regions[rname]
                    labels = {it: label_person(it, cc.items[it], person, tuple(pbox), regions, vis, img, anns,
                                               cc, img.get("status_hints", []))
                              for it in rcfg["items"]}
                    if all(v == -1 for v in labels.values()):
                        continue
                    for ci, rb in enumerate(regions.get(rname, [])):
                        x1, y1, x2, y2 = (int(round(v)) for v in rb)
                        crop = im[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue
                        scale = args.crop_px / max(crop.shape[:2])
                        if scale < 1:
                            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                        rel = Path(rname) / split / f"{img['id']}_{pi}_{ci}.jpg"
                        cv2.imwrite(str(out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        writers[rname].write(json.dumps({
                            "path": rel.as_posix(), "split": split, "labels": labels,
                            "source_id": img.get("source_id"), "site_id": img.get("site_id"),
                            "person_h": round(pbox[3] - pbox[1], 1),
                            "image_id": img["id"], "person": pi, "person_box": [round(v, 1) for v in pbox],
                            "region_box": [round(float(v), 1) for v in rb],
                            "visibility": round(float(vis[ITEM_VIS_PART[rcfg["items"][0]]]), 3),
                            "clothing": ((person or {}).get("attributes") or {}).get("clothing"),
                        }) + "\n")
                        for it, v in labels.items():
                            counts[rname][f"{split}:{it}:{v}"] += 1
        print(f"{split}: done")
    for w in writers.values():
        w.close()
    for r, c in counts.items():
        print(r, dict(sorted(c.items())))


if __name__ == "__main__":
    main()
