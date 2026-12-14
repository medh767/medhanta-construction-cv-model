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

Decision-grade evaluation (review R7). All of it is partial-label aware like `detector`.
select      run several checkpoints on VALID, keep the best mean AP50:95 (the in-training val
            number is biased by partial labels, so the trainer's "best" is not trusted alone)
thresholds  one score threshold per class on VALID: the highest recall with precision >= 0.95
            (falls back to the best F1 and says so when 0.95 cannot be reached)
report      the frozen thresholds on TEST: box recall / precision / counts with a bootstrap 95%
            interval over images, and an image-level "item present / absent" score on images
            that label the class (the nearest thing to the gate's pass / fail)
compare     ONNX vs torch: mean AP50 and AP50:95 must agree within --tol (0.5 point)
latency     seconds per photo of the ONNX model on CPU (report only)
detector    --weights may be a .pth / .ckpt or an exported .onnx; --tta-flip adds a mirrored
            pass fused with Weighted Boxes Fusion (review O6: kept only if it helps on valid);
            YOLO or D-FINE results come in with --pred (same scoring)

  python eval/evaluate.py select --gt data/clean/valid/_annotations.coco.json --out runs/select \
      --weights runs/rfdetr_l_1024/checkpoint_best_total.pth runs/rfdetr_l_1024/checkpoint_best_ema.pth
  python eval/evaluate.py thresholds --gt data/clean/valid/_annotations.coco.json \
      --pred runs/select/c0/results.json --out runs/final/thresholds.json
  python eval/evaluate.py report --gt data/clean/test/_annotations.coco.json \
      --pred runs/final/test/results.json --thresholds runs/final/thresholds.json --out runs/final/operating_point.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import statistics
import sys
import time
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
def load_detector(weights: str, device: str = "auto"):
    """RF-DETR checkpoint (.pth / .ckpt) or exported model (.onnx); both have .predict(image, threshold)."""
    if weights.endswith(".onnx"):
        from rfdetr import RFDETRInference

        return RFDETRInference(weights, device=device)
    from rfdetr import RFDETR

    return RFDETR.from_checkpoint(weights, trust_checkpoint=True)  # our own run output


def _dets_to_rows(dets, name_to_id: dict[str, int], index_names: list[str]) -> list[tuple[int, list[float], float]]:
    names = dets.data.get("class_name") if hasattr(dets, "data") else None
    rows = []
    for k in range(len(dets)):
        if names is not None:
            cname = str(names[k])
        else:  # fine-tuned models: class_id is a 0-based index into the training categories
            cid0 = int(dets.class_id[k])
            cname = index_names[cid0] if 0 <= cid0 < len(index_names) else ""
        cid = name_to_id.get(cname)
        if cid is not None:
            rows.append((cid, [float(v) for v in dets.xyxy[k]], float(dets.confidence[k])))
    return rows


def flip_fuse(a: list[tuple[int, list[float], float]], b_flipped: list[tuple[int, list[float], float]],
              width: float, height: float, iou_thr: float = 0.6) -> list[tuple[int, list[float], float]]:
    """Fuse a normal pass with a mirrored pass (boxes still mirrored) by Weighted Boxes Fusion (O6)."""
    from ensemble_boxes import weighted_boxes_fusion

    def norm(rows, flip):
        out = []
        for _, (x1, y1, x2, y2), _ in rows:
            if flip:
                x1, x2 = width - x2, width - x1
            out.append([min(max(x1 / width, 0), 1), min(max(y1 / height, 0), 1),
                        min(max(x2 / width, 0), 1), min(max(y2 / height, 0), 1)])
        return out

    if not a and not b_flipped:
        return []
    boxes, scores, labels = weighted_boxes_fusion(
        [norm(a, False) or [[0, 0, 0, 0]], norm(b_flipped, True) or [[0, 0, 0, 0]]],
        [[r[2] for r in a] or [0.0], [r[2] for r in b_flipped] or [0.0]],
        [[r[0] for r in a] or [0], [r[0] for r in b_flipped] or [0]],
        iou_thr=iou_thr, skip_box_thr=1e-6, conf_type="avg")
    return [(int(lab), [float(bx[0] * width), float(bx[1] * height), float(bx[2] * width), float(bx[3] * height)],
             float(sc)) for bx, sc, lab in zip(boxes, scores, labels) if sc > 0]


def predict_rfdetr(gt: dict, img_dir: Path, weights: str, threshold: float = 0.01, tta_flip: bool = False,
                   device: str = "auto") -> tuple[list[dict], float]:
    """COCO results for every gt image, and seconds per image (model load not counted)."""
    from PIL import Image, ImageOps

    model = load_detector(weights, device)
    name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
    index_names = [c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
    res = []
    t0 = time.time()
    for img in gt["images"]:
        with Image.open(img_dir / img["file_name"]) as im:
            im = im.convert("RGB")
            rows = _dets_to_rows(model.predict(im, threshold=threshold), name_to_id, index_names)
            if tta_flip:
                flipped = _dets_to_rows(model.predict(ImageOps.mirror(im), threshold=threshold), name_to_id,
                                        index_names)
                rows = flip_fuse(rows, flipped, im.width, im.height)
        for cid, (x1, y1, x2, y2), score in rows:
            res.append({"image_id": img["id"], "category_id": cid, "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": score})
    return res, (time.time() - t0) / max(1, len(gt["images"]))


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
    spi = None
    if args.pred:
        results = json.loads(Path(args.pred).read_text())
    else:
        results, spi = predict_rfdetr(gt, Path(args.gt).parent, args.weights, tta_flip=args.tta_flip,
                                      device=args.device)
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

    report: dict[str, Any] = {"all": table(imgs), "slices": {}, "weights": args.weights, "pred": args.pred,
                              "tta_flip": bool(getattr(args, "tta_flip", False)), "seconds_per_image": spi}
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


# ------------------------------------------------------------------ operating point (R7)
def _iou_xywh(a: list[float], b: list[float]) -> float:
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def _ioa_xywh(det: list[float], region: list[float]) -> float:
    iw = min(det[0] + det[2], region[0] + region[2]) - max(det[0], region[0])
    ih = min(det[1] + det[3], region[1] + region[3]) - max(det[1], region[1])
    return (iw * ih) / max(det[2] * det[3], 1e-9) if iw > 0 and ih > 0 else 0.0


def match_image(gts: list[list[float]], crowds: list[list[float]], dets: list[tuple[float, list[float]]],
                iou_thr: float = 0.5) -> list[tuple[float, bool]]:
    """Greedy COCO-style matching of one class in one image.

    Returns (score, is_true_positive) per detection; detections inside an ignore (crowd) region and
    not matching a real box are left out (neither TP nor FP).
    """
    used: set[int] = set()
    out = []
    for score, box in sorted(dets, key=lambda d: -d[0]):
        best, best_iou = None, iou_thr
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = _iou_xywh(box, g)
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
            out.append((score, True))
        elif any(_ioa_xywh(box, c) >= 0.5 for c in crowds):
            continue
        else:
            out.append((score, False))
    return out


def per_image_matches(gt: dict, results: list[dict], cat_id: int, iou_thr: float = 0.5) -> list[dict]:
    """[{image_id, n_gt, dets: [(score, tp)]}] over the images that label the class."""
    imgs = [i for i in gt["images"] if cat_id in set(i.get("labelled_categories", [])) or
            not i.get("labelled_categories")]
    gts, crowds, dets = defaultdict(list), defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] == cat_id:
            (crowds if a.get("iscrowd") else gts)[a["image_id"]].append(a["bbox"])
    for r in results:
        if r["category_id"] == cat_id:
            dets[r["image_id"]].append((r["score"], r["bbox"]))
    return [{"image_id": i["id"], "n_gt": len(gts[i["id"]]),
             "dets": match_image(gts[i["id"]], crowds[i["id"]], dets[i["id"]], iou_thr)} for i in imgs]


def choose_threshold(matches: list[dict], target_precision: float = 0.95) -> dict[str, Any]:
    """Lowest score keeping precision >= target with the most true positives (highest recall).

    Falls back to the best-F1 threshold, with target_met false, when the target cannot be reached.
    """
    n_gt = sum(m["n_gt"] for m in matches)
    scored = sorted((d for m in matches for d in m["dets"]), key=lambda d: -d[0])
    tp = fp = 0
    best = None   # (tp, fp, score) of the position meeting the target with the most TP
    best_f1 = (0.0, 1.0, 0, 0)
    for k, (score, ok) in enumerate(scored):
        tp += ok
        fp += not ok
        if k + 1 < len(scored) and scored[k + 1][0] == score:
            continue  # evaluate only after the last detection of a tied score
        prec = tp / (tp + fp)
        if prec >= target_precision and (best is None or tp > best[0]):
            best = (tp, fp, score)
        f1 = 2 * tp / (tp + fp + n_gt) if n_gt else 0.0
        if f1 > best_f1[0]:
            best_f1 = (f1, score, tp, fp)
    if best is not None:
        tp_, fp_, thr = best
        met = True
    else:
        _, thr, tp_, fp_ = best_f1
        met = False
    return {"threshold": round(float(thr), 4), "target_precision": target_precision, "target_met": met,
            "recall": round(tp_ / n_gt, 4) if n_gt else None,
            "precision": round(tp_ / (tp_ + fp_), 4) if (tp_ + fp_) else None, "gt_boxes": n_gt}


def counts_at(matches: list[dict], thr: float) -> list[tuple[int, int, int, bool, bool]]:
    """Per image: TP, FP, FN at the threshold, item present (GT), item found (any detection >= thr)."""
    rows = []
    for m in matches:
        tp = sum(1 for s, ok in m["dets"] if s >= thr and ok)
        fp = sum(1 for s, ok in m["dets"] if s >= thr and not ok)
        rows.append((tp, fp, m["n_gt"] - tp, m["n_gt"] > 0, any(s >= thr for s, _ in m["dets"])))
    return rows


def _rates(rows: list[tuple[int, int, int, bool, bool]]) -> dict[str, float | None]:
    tp = sum(r[0] for r in rows)
    fp = sum(r[1] for r in rows)
    fn = sum(r[2] for r in rows)
    ip = sum(1 for r in rows if r[3] and r[4])
    ifp = sum(1 for r in rows if not r[3] and r[4])
    ifn = sum(1 for r in rows if r[3] and not r[4])
    itn = sum(1 for r in rows if not r[3] and not r[4])

    def div(a: int, b: int) -> float | None:
        return a / b if b else None

    return {"recall": div(tp, tp + fn), "precision": div(tp, tp + fp),
            "image_recall": div(ip, ip + ifn), "image_precision": div(ip, ip + ifp),
            "image_specificity": div(itn, itn + ifp), "image_accuracy": div(ip + itn, len(rows))}


def bootstrap_report(rows: list[tuple[int, int, int, bool, bool]], n_boot: int = 1000, seed: int = 0) -> dict:
    """Point values, counts and a 95% bootstrap interval (resampling images) for every rate."""
    point = _rates(rows)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    n = len(rows)
    for _ in range(n_boot if n else 0):
        r = _rates([rows[rng.randrange(n)] for _ in range(n)])
        for k, v in r.items():
            if v is not None:
                samples[k].append(v)
    out: dict[str, Any] = {}
    for k, v in point.items():
        s_ = sorted(samples.get(k, []))
        ci = [round(s_[int(0.025 * (len(s_) - 1))], 4), round(s_[int(0.975 * (len(s_) - 1))], 4)] if s_ else None
        out[k] = {"value": round(v, 4) if v is not None else None, "ci95": ci}
    out["counts"] = {"tp": sum(r[0] for r in rows), "fp": sum(r[1] for r in rows), "fn": sum(r[2] for r in rows),
                     "images": n, "images_with_item": sum(1 for r in rows if r[3])}
    return out


def _load_pred_gt(args: argparse.Namespace) -> tuple[dict, list[dict], list[dict]]:
    gt = load_coco(args.gt)
    results = json.loads(Path(args.pred).read_text())
    names = [n for n in (args.classes or "").split(",") if n]
    cats = [c for c in gt["categories"] if not names or c["name"] in names]
    return gt, results, cats


def cmd_thresholds(args: argparse.Namespace) -> None:
    gt, results, cats = _load_pred_gt(args)
    out = {"classes": {}}
    for c in cats:
        m = per_image_matches(gt, results, c["id"], args.iou)
        if not sum(x["n_gt"] for x in m):
            continue
        out["classes"][c["name"]] = choose_threshold(m, args.target_precision)
    rec = [v["recall"] for v in out["classes"].values() if v["recall"] is not None]
    out["mean_recall"] = round(sum(rec) / len(rec), 4) if rec else None
    out["pred"] = args.pred
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"{'class':20s} {'thr':>6s} {'recall':>7s} {'prec':>6s} {'met':>4s}")
    for k, v in out["classes"].items():
        print(f"{k:20s} {v['threshold']:6.3f} {str(v['recall']):>7s} {str(v['precision']):>6s} "
              f"{'yes' if v['target_met'] else 'NO':>4s}")
    print(f"mean recall at the thresholds: {out['mean_recall']} -> {args.out}")


def cmd_report(args: argparse.Namespace) -> None:
    gt, results, cats = _load_pred_gt(args)
    thr = json.loads(Path(args.thresholds).read_text())["classes"]
    out: dict[str, Any] = {"thresholds_from": args.thresholds, "pred": args.pred, "classes": {}}
    for c in cats:
        if c["name"] not in thr:
            continue
        m = per_image_matches(gt, results, c["id"], args.iou)
        out["classes"][c["name"]] = dict(threshold=thr[c["name"]]["threshold"],
                                         **bootstrap_report(counts_at(m, thr[c["name"]]["threshold"]), args.boot))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))

    def f(v: dict) -> str:
        return "  -  " if v["value"] is None else f"{v['value']:.3f} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}]"

    print(f"{'class':18s} {'thr':>5s} {'box recall [95% CI]':>22s} {'box precision':>22s} "
          f"{'image recall':>22s} {'image specificity':>22s} {'TP/FP/FN':>14s}")
    for k, v in out["classes"].items():
        c = v["counts"]
        print(f"{k:18s} {v['threshold']:5.2f} {f(v['recall']):>22s} {f(v['precision']):>22s} "
              f"{f(v['image_recall']):>22s} {f(v['image_specificity']):>22s} {c['tp']:>4d}/{c['fp']}/{c['fn']}")
    print("->", args.out)


def mean_ap(report: dict, classes: list[str] | None = None) -> tuple[float, float]:
    rows = {k: v for k, v in report["all"].items() if k != "_mean" and (not classes or k in classes)}
    vals = [v for v in rows.values() if v["AP50"] == v["AP50"]]
    if not vals:
        return float("nan"), float("nan")
    return (sum(v["AP50"] for v in vals) / len(vals), sum(v["AP50_95"] for v in vals) / len(vals))


def cmd_select(args: argparse.Namespace) -> None:
    out = Path(args.out)
    names = [n for n in (args.classes or "").split(",") if n]
    rows = []
    for k, w in enumerate(args.weights):
        if not Path(w).exists():
            print(f"skip {w}: not found")
            continue
        sub = out / f"c{k}"
        cmd_detector(argparse.Namespace(gt=args.gt, pred=None, weights=w, out=str(sub), slice_by=[], min_slice=10 ** 9,
                                        tta_flip=False, device="auto"))
        rep = json.loads((sub / "detector_report.json").read_text())
        ap50, ap = mean_ap(rep, names)
        rows.append({"weights": w, "dir": str(sub), "mAP50": round(ap50, 4), "mAP50_95": round(ap, 4)})
        print(f"{w}: mAP50 {ap50:.4f}  mAP50:95 {ap:.4f}")
    if not rows:
        raise SystemExit("no candidate checkpoint found")
    best = max(rows, key=lambda r: (r["mAP50_95"] if r["mAP50_95"] == r["mAP50_95"] else -1, r["mAP50"]))
    (out / "selection.json").write_text(json.dumps({"best": best, "candidates": rows, "gt": args.gt}, indent=1))
    print(f"chosen on valid: {best['weights']} -> {out / 'selection.json'}")


def cmd_compare(args: argparse.Namespace) -> None:
    a, b = json.loads(Path(args.a).read_text()), json.loads(Path(args.b).read_text())
    names = [n for n in (args.classes or "").split(",") if n]
    (a50, a95), (b50, b95) = mean_ap(a, names), mean_ap(b, names)
    res = {"a": args.a, "b": args.b, "mAP50": [a50, b50], "mAP50_95": [a95, b95], "tol": args.tol,
           "ok": abs(a50 - b50) <= args.tol and abs(a95 - b95) <= args.tol}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"mAP50 {a50:.4f} vs {b50:.4f}; mAP50:95 {a95:.4f} vs {b95:.4f}; tolerance {args.tol}: "
          + ("OK" if res["ok"] else "MISMATCH"))
    if not res["ok"]:
        sys.exit(1)


def cmd_latency(args: argparse.Namespace) -> None:
    from PIL import Image
    from rfdetr import RFDETRInference

    gt = load_coco(args.gt)
    model = RFDETRInference(args.weights, device="cpu", runtime_options={"num_threads": args.threads})
    files = [Path(args.gt).parent / i["file_name"] for i in gt["images"][: args.n + 3]]
    times = []
    for k, f in enumerate(files):
        with Image.open(f) as im:
            im = im.convert("RGB")
            t0 = time.perf_counter()
            model.predict(im, threshold=0.3)
            if k >= 3:  # first runs warm up the session
                times.append(time.perf_counter() - t0)
    times.sort()
    res = {"weights": args.weights, "threads": args.threads, "images": len(times),
           "median_s": round(statistics.median(times), 3), "p90_s": round(times[int(0.9 * (len(times) - 1))], 3),
           "note": "ONNX Runtime CPU on the GPU box with --threads threads; the 8-core server may differ"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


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
    d.add_argument("--tta-flip", action="store_true", help="add a mirrored pass, fused by WBF (O6)")
    d.add_argument("--device", default="auto", help="for .onnx: auto / cpu / cuda")
    t = sub.add_parser("thresholds")
    t.add_argument("--gt", required=True)
    t.add_argument("--pred", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--target-precision", type=float, default=0.95)
    r = sub.add_parser("report")
    r.add_argument("--gt", required=True)
    r.add_argument("--pred", required=True)
    r.add_argument("--thresholds", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--boot", type=int, default=1000)
    for x in (t, r):
        x.add_argument("--iou", type=float, default=0.5)
        x.add_argument("--classes", default="", help="comma list (default: every class in the gt)")
    se = sub.add_parser("select")
    se.add_argument("--gt", required=True)
    se.add_argument("--weights", nargs="+", required=True)
    se.add_argument("--out", required=True)
    se.add_argument("--classes", default="")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--tol", type=float, default=0.005)
    c.add_argument("--classes", default="")
    c.add_argument("--out", default=None)
    la = sub.add_parser("latency")
    la.add_argument("--weights", required=True, help=".onnx")
    la.add_argument("--gt", required=True, help="split json; its images are timed")
    la.add_argument("--n", type=int, default=50)
    la.add_argument("--threads", type=int, default=8)
    la.add_argument("--out", required=True)
    p = sub.add_parser("persons")
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True, help="infer/pipeline.py jsonl (image mode)")
    p.add_argument("--out", default="runs/eval_persons")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--slice-by", nargs="*", default=["distance", "clothing", "lighting", "site_type", "source_id"])
    p.add_argument("--min-slice", type=int, default=10)
    args = ap.parse_args()
    {"detector": cmd_detector, "persons": cmd_persons, "thresholds": cmd_thresholds, "report": cmd_report,
     "select": cmd_select, "compare": cmd_compare, "latency": cmd_latency}[args.cmd](args)


if __name__ == "__main__":
    main()
