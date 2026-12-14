#!/usr/bin/env python3
"""GPU-hour estimate of the whole run from the smoke stage's MEASURED speed (review R9).

Inputs: runs/smoke/train/epoch_times.json (RF-DETR Large @1024 training images/s, batch 16) and
runs/smoke/eval/detector_report.json (prediction seconds per image), plus the image counts of
the first merge (data/base). Everything else is an assumption written in the output:
Medium trains ~1.6x faster than Large, validation runs ~3x faster than training per image.

  python scripts/estimate_hours.py --smoke runs/smoke --base data/base --price 0.78
-> runs/smoke/estimate.json + a table on stdout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eaacs_ppe.config import load_classes  # noqa: E402

MEDIUM_SPEEDUP = 1.6   # assumption: Medium @1024 trains this much faster than Large @1024
VAL_SPEEDUP = 3.0      # assumption: validation images/s vs training images/s


def estimate(ips_large: float, s_pred: float, n: dict[str, float], epochs: dict[str, int]) -> list[tuple[str, float]]:
    """Rows of (stage, hours). n: image counts (see main), epochs: main / refine / teacher / noise."""
    def train_h(images: float, val: float, ep: int, ips: float) -> float:
        return ep * (images / ips + val / (ips * VAL_SPEEDUP)) / 3600

    ips_med = ips_large * MEDIUM_SPEEDUP
    rows = [
        ("noise check: footwear + gloves, 2 folds each, Medium@1024",
         train_h(n["noise_train"], n["noise_train"] / 9, epochs["noise"], ips_med) + n["noise_test"] * s_pred / 3600),
        ("teachers helmet/vest/footwear/gloves, Medium@1024",
         train_h(n["teacher_train"], n["teacher_valid"], epochs["teacher"], ips_med)),
        ("pseudo-labels (4 teachers + COCO person)", n["pseudo_predict"] * s_pred / 3600),
        (f"RF-DETR Large@1024, {epochs['main']} epochs", train_h(n["main_train"], n["main_valid"], epochs["main"], ips_large)),
        ("refinement: student relabels + 15 epochs",
         n["pseudo_predict"] * s_pred / 3600 + train_h(n["main_train"], n["main_valid"], epochs["refine"], ips_large)),
        ("checkpoint choice, thresholds, test, TTA check, ONNX", (6 * n["main_valid"] + 3 * n["main_test"]) * s_pred / 3600 + 0.3),
        ("feet / hands crop classifiers (O2)", 2.0),
    ]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", default="runs/smoke")
    ap.add_argument("--base", default="data/base")
    ap.add_argument("--price", type=float, default=0.78, help="$ per GPU hour")
    ap.add_argument("--probation", default="", help="comma list kept out of the helmet / vest teachers")
    ap.add_argument("--repeat-classes", default="improper_footwear,gloves,no_gloves")
    args = ap.parse_args()
    from merge_and_split import repeat_factors

    sm = Path(args.smoke)
    times = json.loads((sm / "train" / "epoch_times.json").read_text())
    ips = times[-1]["images_per_s"]
    rep = json.loads((sm / "eval" / "detector_report.json").read_text())
    s_pred = rep.get("seconds_per_image") or 0.1
    cc = load_classes()
    data = {sp: json.loads((Path(args.base) / sp / "_annotations.coco.json").read_text())
            for sp in ("train", "valid", "test")}
    probation = {s for s in args.probation.split(",") if s}
    n_all = sum(len(d["images"]) for d in data.values())

    def labels(img: dict, group: str) -> bool:
        return {cc.name_to_id[x] for x in cc.teacher_groups[group]} <= set(img.get("labelled_categories", []))

    teacher_train = teacher_valid = pseudo = 0.0
    for g in ("helmet", "vest", "footwear", "gloves"):
        ok = [i for i in data["train"]["images"] if labels(i, g) and (g in ("footwear", "gloves") or
                                                                     i.get("source_id") not in probation)]
        teacher_train += len(ok)
        teacher_valid += sum(1 for i in data["valid"]["images"] if labels(i, g))
    for g in ("helmet", "vest", "footwear", "gloves", "person"):
        pseudo += sum(1 for d in data.values() for i in d["images"] if not labels(i, g))
    noise_imgs = sum(1 for d in data.values() for i in d["images"] if labels(i, "footwear")) + \
        sum(1 for d in data.values() for i in d["images"] if labels(i, "gloves"))
    rare = {cc.name_to_id[x] for x in args.repeat_classes.split(",") if x}
    by_file: dict[int, set] = {}
    for a in data["train"]["annotations"]:
        by_file.setdefault(a["image_id"], set()).add(a["category_id"])
    classes = {str(i["id"]): by_file.get(i["id"], set()) for i in data["train"]["images"]}
    main_train = sum(repeat_factors(classes, rare).values())
    n = {"noise_train": noise_imgs * 0.9, "noise_test": noise_imgs, "teacher_train": teacher_train,
         "teacher_valid": teacher_valid, "pseudo_predict": pseudo, "main_train": main_train,
         "main_valid": len(data["valid"]["images"]), "main_test": len(data["test"]["images"])}
    epochs = {"main": 50, "refine": 15, "teacher": 15, "noise": 12}
    rows = estimate(ips, s_pred, n, epochs)
    total = sum(h for _, h in rows)
    lines = [f"Measured on this GPU: RF-DETR Large@1024 trains {ips:.1f} images/s (batch 16), "
             f"predicts {s_pred:.3f} s/image. Images in the first merge: {n_all}.",
             f"Assumptions: Medium {MEDIUM_SPEEDUP}x faster than Large, validation {VAL_SPEEDUP}x faster than training.", ""]
    lines += [f"{h:6.1f} h  {name}" for name, h in rows]
    lines += [f"{total:6.1f} h  TOTAL from now  (~${total * args.price:.0f} at ${args.price}/h); "
              f"range {total * 0.8:.0f}-{total * 1.3:.0f} h"]
    out = {"images_per_s_large": ips, "seconds_per_image_predict": s_pred, "counts": n, "epochs": epochs,
           "rows": [{"stage": a, "hours": round(b, 2)} for a, b in rows], "total_hours": round(total, 1),
           "price_per_hour": args.price, "total_cost": round(total * args.price, 1)}
    (sm / "estimate.json").write_text(json.dumps(out, indent=1))
    (sm / "estimate.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
