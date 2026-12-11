#!/usr/bin/env python3
"""Full inference: camera frame -> per-worker PPE status JSON.

  Stage A  PPE detector: RF-DETR checkpoint, optional D-FINE ONNX fused with
           Weighted Boxes Fusion; tiled inference (SAHI-style, via
           supervision.InferenceSlicer) for far / small workers on CCTV
  Stage B  persons + 17 body points: RTMDet-m person + RTMPose-l (rtmlib, ONNX,
           Apache-2.0; no mmcv needed). Detector "person" boxes that RTMDet
           missed are added (far workers)
  Stage C  crop classifiers per body region (runs/crops_<region>/best.pt)
  Stage D  fusion -> worn / not_worn / not_visible per item, ByteTrack
           (trackers package) + 2 s majority vote for video, zone rules ->
           compliant / non_compliant / needs_check

Any stage whose weights are not given is skipped (the structure still runs:
with no detector and no crops, every item is not_visible -> needs_check).

Examples:
  python infer/pipeline.py --source site.jpg --detector runs/rfdetr_l_1024/checkpoint_best_total.pth \
      --crops-dir runs --out out/site.jsonl
  python infer/pipeline.py --source cam2.mp4 --camera example_cam --detector ... --crops-dir runs --tile
  python infer/pipeline.py --source rtsp://... --camera gate1 --emit-every 1.0 ...

Output: one JSON object per worker per image (or per --emit-every seconds of
video), one per line. Schema: docs/MODEL-PLAN.md "Output".
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_classes, load_zones  # noqa: E402
from eaacs_ppe.fusion import (  # noqa: E402
    ITEM_VIS_PART,
    FusionParams,
    ItemEvidence,
    TrackVoter,
    attach_items_to_workers,
    decide_item,
    zone_decision,
    zone_of,
)
from eaacs_ppe.keypoints import box_iou, part_visibility, region_boxes, xyxy_to_xywh  # noqa: E402

RTMDET_PERSON = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                 "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.zip")
RTMPOSE_L = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
             "rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.zip")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- Stage A
class RFDETRDetector:
    def __init__(self, weights: str, threshold: float = 0.25, tile: bool = False, tile_px: int | None = None):
        from rfdetr import RFDETR

        self.model = RFDETR.from_checkpoint(weights)
        try:
            self.model.optimize_for_inference()
        except Exception as e:  # e.g. CPU-only build
            print(f"optimize_for_inference skipped: {e}")
        self.threshold = threshold
        self.tile = tile
        self.tile_px = tile_px or int(getattr(self.model.model_config, "resolution", 1024))

    def _predict(self, rgb):
        return self.model.predict(rgb, threshold=self.threshold)

    def __call__(self, bgr) -> list[dict[str, Any]]:
        import supervision as sv

        rgb = bgr[:, :, ::-1].copy()
        dets = self._predict(rgb)
        h, w = bgr.shape[:2]
        if self.tile and max(h, w) > 1.3 * self.tile_px:
            # tiles are BGR slices of the frame; RF-DETR wants RGB
            slicer = sv.InferenceSlicer(callback=lambda tile: self._predict(tile[:, :, ::-1].copy()),
                                        slice_wh=self.tile_px, overlap_wh=self.tile_px // 5,
                                        iou_threshold=0.5)
            tiled = slicer(bgr)
            dets = sv.Detections.merge([dets, tiled]).with_nms(threshold=0.5, class_agnostic=False)
        names = dets.data.get("class_name")
        return [{"box": tuple(float(v) for v in dets.xyxy[i]), "category": str(names[i]),
                 "score": float(dets.confidence[i])} for i in range(len(dets))]


class DFineOnnxDetector:
    """D-FINE / DEIM exported with tools/deployment/export_onnx.py (train/train_dfine.md step 6)."""

    def __init__(self, onnx_path: str, id_to_name: dict[int, str], size: int = 1024, threshold: float = 0.25,
                 device: str = "cuda"):
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") \
            else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(onnx_path, providers=providers)
        self.inputs = [i.name for i in self.sess.get_inputs()]  # expected: images, orig_target_sizes
        self.size, self.threshold, self.id_to_name = size, threshold, id_to_name

    def __call__(self, bgr) -> list[dict[str, Any]]:
        import cv2
        import numpy as np

        h, w = bgr.shape[:2]
        x = cv2.resize(bgr[:, :, ::-1], (self.size, self.size)).astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
        labels, boxes, scores = self.sess.run(None, {self.inputs[0]: x,
                                                     self.inputs[1]: np.array([[w, h]], dtype=np.int64)})
        out = []
        for lab, box, sc in zip(labels[0], boxes[0], scores[0]):
            name = self.id_to_name.get(int(lab))
            if sc >= self.threshold and name:
                out.append({"box": tuple(float(v) for v in box), "category": name, "score": float(sc)})
        return out


def fuse_wbf(det_lists: list[list[dict]], img_w: int, img_h: int, names: list[str],
             weights: list[float] | None = None, iou_thr: float = 0.55, skip: float = 0.1) -> list[dict]:
    """Weighted Boxes Fusion of several detectors (ensemble_boxes, MIT)."""
    from ensemble_boxes import weighted_boxes_fusion

    idx = {n: i for i, n in enumerate(names)}
    boxes, scores, labels = [], [], []
    for dl in det_lists:
        boxes.append([[min(max(b["box"][0] / img_w, 0), 1), min(max(b["box"][1] / img_h, 0), 1),
                       min(max(b["box"][2] / img_w, 0), 1), min(max(b["box"][3] / img_h, 0), 1)] for b in dl])
        scores.append([b["score"] for b in dl])
        labels.append([idx[b["category"]] for b in dl])
    fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, weights=weights, iou_thr=iou_thr, skip_box_thr=skip)
    return [{"box": (b[0] * img_w, b[1] * img_h, b[2] * img_w, b[3] * img_h), "category": names[int(lab)],
             "score": float(s)} for b, s, lab in zip(fb, fs, fl)]


# ---------------------------------------------------------------- Stage B
class PoseModel:
    def __init__(self, device: str = "cuda", backend: str = "onnxruntime", person_thr: float = 0.3):
        from rtmlib import RTMDet, RTMPose

        self.det = RTMDet(onnx_model=RTMDET_PERSON, model_input_size=(640, 640), backend=backend, device=device,
                          score_thr=person_thr)
        self.pose = RTMPose(onnx_model=RTMPOSE_L, model_input_size=(288, 384), backend=backend, device=device)

    def persons(self, bgr) -> list[tuple[float, float, float, float]]:
        return [tuple(float(v) for v in b) for b in self.det(bgr)]

    def keypoints(self, bgr, boxes) -> tuple[list, list]:
        if not boxes:
            return [], []
        k, s = self.pose(bgr, bboxes=[list(b) for b in boxes])
        return k.tolist(), s.tolist()


# ---------------------------------------------------------------- Stage C
class CropClassifiers:
    def __init__(self, crops_dir: str, device: str = "cuda"):
        import torch
        from timm.data import create_transform

        from eaacs_ppe.crop_model import load_checkpoint

        self.torch, self.device = torch, device
        self.models = {}
        for region in ("head", "torso", "hands", "feet"):
            p = Path(crops_dir) / f"crops_{region}" / "best.pt"
            if p.exists():
                model, ckpt = load_checkpoint(str(p), device)
                self.models[region] = (model, create_transform(**ckpt["data_cfg"], is_training=False))
        print("crop classifiers:", list(self.models) or "none")

    def __call__(self, bgr, regions: dict[str, list]) -> dict[str, tuple[float, float, float]]:
        """{item: (p_worn, p_not_worn, p_not_visible)} for one worker."""
        from PIL import Image

        out: dict[str, tuple[float, float, float]] = {}
        for region, (model, tf) in self.models.items():
            crops = []
            for x1, y1, x2, y2 in regions.get(region, []):
                c = bgr[int(y1):int(y2), int(x1):int(x2), ::-1]
                if c.size:
                    crops.append(tf(Image.fromarray(c.copy())))
            if not crops:
                continue
            with self.torch.no_grad():
                logits = model(self.torch.stack(crops).to(self.device))
            for item, lg in logits.items():
                probs = lg.float().softmax(-1).cpu().tolist()
                # left/right hands or feet: use the clearest view, average the clear ones
                clear = [p for p in probs if p[2] < 0.5] or [min(probs, key=lambda p: p[2])]
                out[item] = tuple(sum(p[k] for p in clear) / len(clear) for k in range(3))
        return out


# ---------------------------------------------------------------- Pipeline
class Pipeline:
    def __init__(self, args: argparse.Namespace):
        self.cc = load_classes()
        self.category_item = {c["name"]: (c["item"], c["polarity"]) for c in self.cc.categories}
        self.params = FusionParams()
        self.detectors = []
        if args.detector:
            self.detectors.append(RFDETRDetector(args.detector, args.det_threshold, args.tile))
        if args.dfine_onnx:
            self.detectors.append(DFineOnnxDetector(args.dfine_onnx, self.cc.id_to_name, args.dfine_size,
                                                    args.det_threshold, args.device))
        self.pose = PoseModel(args.device)
        self.crops = CropClassifiers(args.crops_dir, args.device) if args.crops_dir else None
        zones_cfg = load_zones(args.zones)
        self.zone_rules = zones_cfg["zone_rules"]
        self.default_zone = zones_cfg.get("default_zone", "general")
        self.cam_zones = (zones_cfg.get("cameras", {}).get(args.camera) or {}).get("zones", [])
        self.camera = args.camera
        self.has_negative = {k: bool(v.get("negative")) for k, v in self.cc.items.items()}

    def detect_items(self, bgr) -> list[dict]:
        if not self.detectors:
            return []
        lists = [d(bgr) for d in self.detectors]
        if len(lists) == 1:
            return lists[0]
        h, w = bgr.shape[:2]
        return fuse_wbf(lists, w, h, [c["name"] for c in self.cc.categories])

    def workers(self, bgr, items: list[dict]) -> list[dict]:
        h, w = bgr.shape[:2]
        persons = self.pose.persons(bgr)
        # far workers: detector person boxes that RTMDet missed
        for d in items:
            if d["category"] == "person" and d["score"] >= 0.4 and all(box_iou(d["box"], p) < 0.3 for p in persons):
                persons.append(d["box"])
        kpts, scores = self.pose.keypoints(bgr, persons)
        workers = []
        for box, kp, sc in zip(persons, kpts, scores):
            regions = region_boxes(box, kp, sc, w, h)
            vis = part_visibility(sc)
            ev = {it: ItemEvidence(visibility=vis[ITEM_VIS_PART[it]]) for it in self.cc.items}
            workers.append({"box": box, "regions": regions, "evidence": ev, "keypoints": kp, "kp_scores": sc})
        attach_items_to_workers([d for d in items if d["category"] != "person"], workers, self.category_item,
                                self.params.attach_ioa)
        if self.crops is not None and self.crops.models:
            for wk in workers:
                for item, probs in self.crops(bgr, wk["regions"]).items():
                    wk["evidence"][item].crop = probs
        for wk in workers:
            ph = wk["box"][3] - wk["box"][1]
            wk["status"] = {it: decide_item(it, ev, ph, self.has_negative[it], self.params)
                            for it, ev in wk["evidence"].items()}
        return workers

    def record(self, wk: dict, statuses: dict, img_w: int, img_h: int, frame: int, t: float,
               track_id: int | None) -> dict:
        zone = zone_of(wk["box"], img_w, img_h, self.cam_zones, self.default_zone)
        required = self.zone_rules.get(zone, self.zone_rules.get(self.default_zone, []))
        items = {}
        for it, (st, conf) in statuses.items():
            ev: ItemEvidence = wk["evidence"][it]
            items[it] = {"status": st, "confidence": round(float(conf), 3),
                         "evidence": {"detector_worn": round(ev.det_pos, 3), "detector_not_worn": round(ev.det_neg, 3),
                                      "crop": [round(p, 3) for p in ev.crop] if ev.crop else None,
                                      "visibility": round(ev.visibility, 3)}}
        return {
            "camera": self.camera, "frame": frame, "time_s": round(t, 2),
            "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "track_id": track_id, "bbox": [round(v, 1) for v in xyxy_to_xywh(wk["box"])],
            "zone": zone, "required": required, **zone_decision(statuses, required), "items": items,
        }


def iter_frames(source: str) -> Iterator[tuple[int, float, Any, str]]:
    import cv2

    p = Path(source)
    if p.is_dir() or (p.suffix.lower() in IMG_EXT):
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is not None:
                yield i, 0.0, img, f.name
        return
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    i = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps if not source.startswith(("rtsp://", "http")) else time.time() - t0
        yield i, t, frame, source
        i += 1
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="image, folder, video file or rtsp:// url")
    ap.add_argument("--out", default="-", help="jsonl file, or - for stdout")
    ap.add_argument("--camera", default="example_cam", help="camera name in configs/zones.yaml")
    ap.add_argument("--zones", default=None)
    ap.add_argument("--detector", default=None, help="RF-DETR checkpoint_best_total.pth")
    ap.add_argument("--dfine-onnx", default=None, help="D-FINE/DEIM ONNX for WBF ensemble")
    ap.add_argument("--dfine-size", type=int, default=1024)
    ap.add_argument("--det-threshold", type=float, default=0.25)
    ap.add_argument("--tile", action="store_true", help="tiled inference for large CCTV frames")
    ap.add_argument("--crops-dir", default=None, help="folder with crops_<region>/best.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--window", type=float, default=2.0, help="video decision window, seconds")
    ap.add_argument("--emit-every", type=float, default=1.0, help="video: seconds between outputs per worker")
    ap.add_argument("--stride", type=int, default=1, help="video: process every Nth frame")
    args = ap.parse_args()

    pipe = Pipeline(args)
    out = sys.stdout if args.out == "-" else open(args.out, "w", encoding="utf-8")
    is_video = not (Path(args.source).is_dir() or Path(args.source).suffix.lower() in IMG_EXT)
    tracker = voter = None
    last_emit: dict[int, float] = {}
    if is_video:
        import numpy as np
        import supervision as sv
        from trackers import ByteTrackTracker

        tracker = ByteTrackTracker(track_activation_threshold=0.25, minimum_consecutive_frames=2)
        voter = TrackVoter(window_s=args.window)
    for frame_no, t, bgr, name in iter_frames(args.source):
        if is_video and frame_no % args.stride:
            continue
        h, w = bgr.shape[:2]
        workers = pipe.workers(bgr, pipe.detect_items(bgr))
        if not is_video:
            for wk in workers:
                rec = pipe.record(wk, wk["status"], w, h, frame_no, t, None)
                rec["image"] = name
                out.write(json.dumps(rec) + "\n")
            continue
        if not workers:
            tracker.update(sv.Detections.empty())
            continue
        dets = sv.Detections(xyxy=np.array([wk["box"] for wk in workers], dtype=np.float32),
                             confidence=np.full(len(workers), 0.9, dtype=np.float32),
                             class_id=np.zeros(len(workers), dtype=int))
        tracked = tracker.update(dets)
        for k in range(len(tracked)):
            tid = int(tracked.tracker_id[k]) if tracked.tracker_id is not None else -1
            if tid < 0:
                continue
            box = tuple(float(v) for v in tracked.xyxy[k])
            wk = max(workers, key=lambda x: box_iou(x["box"], box))
            voter.add(tid, t, wk["status"])
            if t - last_emit.get(tid, -1e9) >= args.emit_every:
                last_emit[tid] = t
                out.write(json.dumps(pipe.record(wk, voter.decide(tid), w, h, frame_no, t, tid)) + "\n")
        voter.drop_stale(t)
    if out is not sys.stdout:
        out.close()


if __name__ == "__main__":
    main()
