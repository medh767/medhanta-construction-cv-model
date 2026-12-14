#!/usr/bin/env python3
"""Stage A: train the RF-DETR PPE detector (main model).

Licence guard: only Apache-2.0 RF-DETR sizes are allowed (Nano, Small,
Medium, Large). XLarge / 2XLarge ship under PML 1.0 in `rfdetr[plus]` and need
a Roboflow Enterprise licence for commercial self-hosting -> refused unless
--allow-pml (for a comparison run only).

Accuracy-first default (review 14 Dec 2026, R2 + O4): RF-DETR Large at 1024 px
(multiple of 32), EMA on, 50 epochs, cosine LR down to 5% (min_factor 0.05),
batch 16 (fixed, not "auto": same training semantics on every GPU), 12 workers,
NO early stopping (the in-training val mAP is biased by partial labels; the final
checkpoint is chosen with eval/evaluate.py select on valid), unreadable images
skipped, mild augmentation (flip, brightness/contrast, small affine, light JPEG /
blur; never vertical flip or big rotations: workers stand upright).

Each epoch's training time is written to <output>/epoch_times.json (used by the
smoke stage to measure real speed and by the puller to watch progress).

Dataset: the folder written by scripts/merge_and_split.py
  <data>/train/_annotations.coco.json (+ images), <data>/valid/..., <data>/test/...

Outputs in --output: checkpoint_best_total.pth (use this), checkpoint_best_ema.pth,
checkpoint_best_regular.pth, last.ckpt (resume), training_config.json, TensorBoard logs.

Examples:
  python train/train_rfdetr.py --data data/clean --output runs/rfdetr_l_1024
  python train/train_rfdetr.py --data data/clean --output runs/rfdetr_l_1024 --resume runs/rfdetr_l_1024/last.ckpt
  python train/train_rfdetr.py --data data/refine --output runs/rfdetr_l_1024_refine --epochs 15 \
      --lr 2e-5 --lr-encoder 3e-5 --pretrain-weights runs/rfdetr_l_1024/checkpoint_best_total.pth
  python train/train_rfdetr.py --data data/smoke --output runs/smoke --epochs 1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

APACHE_VARIANTS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}
PML_VARIANTS = {"xlarge": "RFDETRXLarge", "2xlarge": "RFDETR2XLarge"}

# O4: mild augmentation (Albumentations, needs rfdetr[augment]). No vertical flip, no big
# rotation: workers stand upright. Transforms that fail to build are logged and skipped by rfdetr.
AUG_PRESETS = {
    "mild": {
        "HorizontalFlip": {"p": 0.5},
        "RandomBrightnessContrast": {"brightness_limit": 0.2, "contrast_limit": 0.2, "p": 0.5},
        "Affine": {"scale": [0.8, 1.2], "rotate": [-7, 7], "p": 0.5},
        "ImageCompression": {"quality_range": [60, 100], "p": 0.2},
        "GaussianBlur": {"blur_limit": [3, 5], "p": 0.1},
    },
    "flip": {"HorizontalFlip": {"p": 0.5}},  # the library default
    "none": {},
}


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


def install_epoch_timer(path: Path, images_per_epoch: int) -> None:
    """Record train time per epoch in `path` (json list). Best effort: a missing hook only loses the log.

    rfdetr.RFDETR.train imports build_trainer from rfdetr.training at call time, so wrapping that
    attribute adds one PyTorch Lightning callback without touching the library.
    """
    try:
        import rfdetr.training as rt
        from pytorch_lightning import Callback
    except Exception as e:  # pragma: no cover - needs the training extras
        print(f"epoch timer off: {e}")
        return
    rows = json.loads(path.read_text()) if path.exists() else []

    class EpochTimer(Callback):
        t0 = 0.0

        def on_train_epoch_start(self, trainer, pl_module):  # noqa: ANN001
            self.t0 = time.time()

        def on_train_epoch_end(self, trainer, pl_module):  # noqa: ANN001
            secs = time.time() - self.t0
            rows.append({"epoch": int(trainer.current_epoch), "train_s": round(secs, 1),
                         "images": images_per_epoch,
                         "images_per_s": round(images_per_epoch / max(secs, 1e-6), 2),
                         "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
            path.write_text(json.dumps(rows, indent=1))

    orig = rt.build_trainer

    def build_trainer(*a, **kw):  # noqa: ANN002, ANN003
        kw["extra_callbacks"] = [*(kw.get("extra_callbacks") or ()), EpochTimer()]
        return orig(*a, **kw)

    rt.build_trainer = build_trainer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with train/ valid/ test/")
    ap.add_argument("--output", required=True)
    ap.add_argument("--variant", default="large", choices=[*APACHE_VARIANTS, *PML_VARIANTS])
    ap.add_argument("--allow-pml", action="store_true", help="allow PML-1.0 XL/2XL (comparison only, not product)")
    ap.add_argument("--resolution", type=int, default=1024, help="input size; multiple of 32")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", default="16", help='an integer (default 16), or "auto"')
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-encoder", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--lr-scheduler", default="cosine", choices=["cosine", "step"])
    ap.add_argument("--min-lr-factor", type=float, default=0.05, help="cosine ends at lr x this")
    ap.add_argument("--aug", default="mild", choices=list(AUG_PRESETS), help="augmentation preset (O4)")
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=False,
                    help="off by default: pick the checkpoint with eval/evaluate.py select")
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
        ctor["trust_checkpoint"] = True  # our own earlier checkpoint (refinement round)
    model = model_cls(**ctor)

    batch = args.batch_size if args.batch_size == "auto" else int(args.batch_size)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eaacs_run.json").write_text(json.dumps({"args": vars(args), "dataset": stats}, indent=1))
    per_epoch = stats["train"]["images"] if batch == "auto" else (
        stats["train"]["images"] // (batch * args.grad_accum)) * batch * args.grad_accum
    install_epoch_timer(out / "epoch_times.json", per_epoch)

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
        lr_scheduler=args.lr_scheduler,
        lr_scheduler_kwargs={"min_factor": args.min_lr_factor} if args.lr_scheduler == "cosine" else {},
        aug_config=AUG_PRESETS[args.aug],
        skip_unreadable_images=True,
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
