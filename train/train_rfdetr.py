#!/usr/bin/env python3
"""Stage A: train the RF-DETR PPE detector (main model).

Licence guard: only Apache-2.0 RF-DETR sizes are allowed (Nano, Small,
Medium, Large). XLarge / 2XLarge ship under PML 1.0 in `rfdetr[plus]` and need
a Roboflow Enterprise licence for commercial self-hosting -> refused unless
--allow-pml (for a comparison run only).

Accuracy-first default: RF-DETR Large at 1024 px (multiple of 32 required for
detection checkpoints), EMA on, 60 epochs, early stopping on val mAP.

Dataset: the folder written by scripts/merge_and_split.py
  <data>/train/_annotations.coco.json (+ images), <data>/valid/..., <data>/test/...

Outputs in --output: checkpoint_best_total.pth (use this), checkpoint_best_ema.pth,
checkpoint_best_regular.pth, last.ckpt (resume), training_config.json, TensorBoard logs.

Examples (RunPod, 1x A100 80GB / H100 80GB):
  python train/train_rfdetr.py --data data/merged --output runs/rfdetr_l_1024
  python train/train_rfdetr.py --data data/merged --output runs/rfdetr_l_1280 --resolution 1280 \
      --gradient-checkpointing
  python train/train_rfdetr.py --data data/merged --output runs/rfdetr_l_1024 --resume runs/rfdetr_l_1024/last.ckpt
  python train/train_rfdetr.py --data data/merged --output runs/smoke --epochs 1 --variant small --resolution 512
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

APACHE_VARIANTS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}
PML_VARIANTS = {"xlarge": "RFDETRXLarge", "2xlarge": "RFDETR2XLarge"}


def check_dataset(data: Path) -> dict:
    stats = {}
    for split in ("train", "valid"):
        p = data / split / "_annotations.coco.json"
        if not p.exists():
            raise SystemExit(f"missing {p}; run scripts/merge_and_split.py first")
        d = json.loads(p.read_text())
        stats[split] = {"images": len(d["images"]), "boxes": sum(1 for a in d["annotations"] if not a.get("iscrowd"))}
        stats["categories"] = [c["name"] for c in sorted(d["categories"], key=lambda c: c["id"])]
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with train/ valid/ test/")
    ap.add_argument("--output", required=True)
    ap.add_argument("--variant", default="large", choices=[*APACHE_VARIANTS, *PML_VARIANTS])
    ap.add_argument("--allow-pml", action="store_true", help="allow PML-1.0 XL/2XL (comparison only, not product)")
    ap.add_argument("--resolution", type=int, default=1024, help="input size; multiple of 32")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", default="auto", help='"auto" (CUDA) or an integer')
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-encoder", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--gradient-checkpointing", action="store_true", help="~35%% less memory, ~20%% slower")
    ap.add_argument("--resume", default=None, help="last.ckpt to continue a stopped run")
    ap.add_argument("--pretrain-weights", default=None, help="start from our own earlier checkpoint")
    ap.add_argument("--wandb", action="store_true", help="needs WANDB_API_KEY in the environment")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.variant in PML_VARIANTS and not args.allow_pml:
        raise SystemExit(f"{args.variant} is PML-1.0 (not Apache-2.0). Use --allow-pml only for a comparison run.")
    if args.resolution % 32:
        raise SystemExit("--resolution must be a multiple of 32 for RF-DETR detection models")

    data = Path(args.data)
    stats = check_dataset(data)
    print(json.dumps(stats, indent=1))

    import torch

    torch.manual_seed(args.seed)
    import rfdetr

    cls_name = {**APACHE_VARIANTS, **PML_VARIANTS}[args.variant]
    model_cls = getattr(rfdetr, cls_name)
    ctor = {}
    if args.gradient_checkpointing:
        ctor["gradient_checkpointing"] = True  # constructor-only option
    if args.pretrain_weights:
        ctor["pretrain_weights"] = args.pretrain_weights
    model = model_cls(**ctor)

    batch = args.batch_size if args.batch_size == "auto" else int(args.batch_size)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eaacs_run.json").write_text(json.dumps({"args": vars(args), "dataset": stats}, indent=1))

    model.train(
        dataset_dir=str(data),
        output_dir=str(out),
        resolution=args.resolution,
        epochs=args.epochs,
        batch_size=batch,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        lr_encoder=args.lr_encoder,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        num_workers=args.num_workers,
        use_ema=True,
        early_stopping=args.early_stopping,
        early_stopping_patience=args.patience,
        resume=args.resume,
        tensorboard=True,
        wandb=args.wandb,
        log_per_class_metrics=True,
        run_test=(data / "test" / "_annotations.coco.json").exists(),
    )
    print(f"done. weights: {out / 'checkpoint_best_total.pth'}")
    print("next: python eval/evaluate.py detector --gt", data / "test/_annotations.coco.json",
          "--weights", out / "checkpoint_best_total.pth")


if __name__ == "__main__":
    sys.exit(main())
