#!/usr/bin/env python3
"""Stage C: train the body-part crop classifiers (timm).

One model per region (head, torso, hands, feet; configs/classes.yaml `regions`),
one 3-way head per item (worn / not_worn / not_visible). Unknown labels (-1)
are ignored in the loss, so partially labelled sources are safe.

The goal is not_worn RECALL (plan section 12): rare not_worn samples are
over-sampled, and the best epoch is chosen by mean not_worn recall with
precision >= 0.5 as a floor.

Backbones (weights licence checked; ConvNeXt-V2 weights are CC-BY-NC, so not used):
  eva02_base_patch14_448.mim_in22k_ft_in22k_in1k   MIT          default, best accuracy
  convnext_base.fb_in22k_ft_in1k_384               Apache-2.0   faster alternative
  eva02_small_patch14_336.mim_in22k_ft_in1k        MIT          for edge boxes

  python train/train_crop_classifiers.py --region head
  python train/train_crop_classifiers.py --region feet --backbone convnext_base.fb_in22k_ft_in1k_384
  for r in head torso hands feet; do python train/train_crop_classifiers.py --region $r; done
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_classes  # noqa: E402
from eaacs_ppe.crop_model import PartClassifier, check_backbone_licence, save_checkpoint  # noqa: E402

STATUS = ["worn", "not_worn", "not_visible"]


class CropDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], items: list[str], transform):
        self.root, self.rows, self.items, self.t = root, rows, items, transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        from PIL import Image

        r = self.rows[i]
        with Image.open(self.root / r["path"]) as im:
            x = self.t(im.convert("RGB"))
        y = torch.tensor([int(r["labels"].get(it, -1)) for it in self.items], dtype=torch.long)
        return x, y


def read_rows(root: Path, region: str) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    with open(root / region / "labels.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.setdefault(r["split"], []).append(r)
    return rows


def sample_weights(rows: list[dict], items: list[str]) -> list[float]:
    """Over-sample crops that carry a not_worn label (rare and most important)."""
    freq = Counter((it, r["labels"].get(it, -1)) for r in rows for it in items)
    w = []
    for r in rows:
        best = 1.0
        for it in items:
            v = r["labels"].get(it, -1)
            if v == 1:
                best = max(best, math.sqrt(freq[(it, 0)] / max(1, freq[(it, 1)])))
        w.append(min(best, 10.0))
    return w


def class_weights(rows: list[dict], item: str) -> torch.Tensor:
    c = Counter(r["labels"].get(item, -1) for r in rows)
    n = [max(1, c[k]) for k in range(3)]
    tot = sum(n)
    return torch.tensor([math.sqrt(tot / (3 * v)) for v in n], dtype=torch.float)


@torch.no_grad()
def evaluate(model, loader, items, device) -> dict:
    model.eval()
    conf = {it: torch.zeros(3, 3, dtype=torch.long) for it in items}  # [gt, pred]
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(x)
        for j, it in enumerate(items):
            pred = out[it].float().argmax(1).cpu()
            gt = y[:, j]
            m = gt >= 0
            for g, p in zip(gt[m].tolist(), pred[m].tolist()):
                conf[it][g, p] += 1
    res = {}
    for it, c in conf.items():
        tp = c[1, 1].item()
        rec = tp / max(1, c[1].sum().item())
        prec = tp / max(1, c[:, 1].sum().item())
        acc = c.diag().sum().item() / max(1, c.sum().item())
        res[it] = {"not_worn_recall": round(rec, 4), "not_worn_precision": round(prec, 4),
                   "accuracy": round(acc, 4), "n": int(c.sum().item()), "confusion": c.tolist()}
    return res


def score(res: dict) -> float:
    """Model selection: mean not_worn recall, zeroed for items whose precision falls below 0.5."""
    vals = [v["not_worn_recall"] if v["not_worn_precision"] >= 0.5 else 0.0 for v in res.values() if v["n"]]
    return sum(vals) / max(1, len(vals))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", required=True, choices=["head", "torso", "hands", "feet"])
    ap.add_argument("--crops", default="data/crops")
    ap.add_argument("--output", default=None, help="default runs/crops_<region>")
    ap.add_argument("--backbone", default="eva02_base_patch14_448.mim_in22k_ft_in22k_in1k")
    ap.add_argument("--allow-noncommercial", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5, help="backbone LR; heads use 10x")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from timm.data import create_transform, resolve_data_config

    lic = check_backbone_licence(args.backbone, args.allow_noncommercial)
    cc = load_classes()
    items = cc.regions[args.region]["items"]
    root = Path(args.crops)
    out = Path(args.output or f"runs/crops_{args.region}")
    out.mkdir(parents=True, exist_ok=True)

    model = PartClassifier(args.backbone, items, pretrained=True).to(args.device)
    data_cfg = resolve_data_config({}, model=model.backbone)
    t_train = create_transform(**data_cfg, is_training=True, auto_augment="rand-m7-mstd0.5", re_prob=0.2,
                               hflip=0.5, scale=(0.6, 1.0))
    t_eval = create_transform(**data_cfg, is_training=False)
    rows = read_rows(root, args.region)
    print({s: len(r) for s, r in rows.items()}, "items:", items, "backbone licence:", lic)

    train_ds = CropDataset(root, rows["train"], items, t_train)
    val_ds = CropDataset(root, rows["valid"], items, t_eval)
    sampler = WeightedRandomSampler(sample_weights(rows["train"], items), num_samples=len(train_ds), replacement=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                          pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size * 2, num_workers=args.workers, pin_memory=True)

    losses = {it: nn.CrossEntropyLoss(weight=class_weights(rows["train"], it).to(args.device), ignore_index=-1,
                                      label_smoothing=args.label_smoothing) for it in items}
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.heads.parameters(), "lr": args.lr * 10},
    ], weight_decay=args.weight_decay)
    steps = args.epochs * len(train_dl)
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    best, history = -1.0, []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                out_ = model(x)
                loss = sum(losses[it](out_[it].float(), y[:, j]) for j, it in enumerate(items)
                           if (y[:, j] >= 0).any())
            if not torch.is_tensor(loss):
                continue  # whole batch unknown for every item
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            if i % 100 == 0:
                print(f"epoch {epoch} step {i}/{len(train_dl)} loss {loss.item():.4f}", flush=True)
        res = evaluate(model, val_dl, items, args.device)
        s = score(res)
        history.append({"epoch": epoch, "train_loss": total / max(1, len(train_dl)), "score": s, "val": res})
        print(f"epoch {epoch}: score {s:.4f} " + " ".join(f"{k}:R{v['not_worn_recall']}/P{v['not_worn_precision']}"
                                                         for k, v in res.items()))
        if s > best:
            best = s
            save_checkpoint(str(out / "best.pt"), model, args.region, dict(data_cfg),
                            {"epoch": epoch, "val": res, "backbone_licence": lic})
        (out / "history.json").write_text(json.dumps(history, indent=1))
    save_checkpoint(str(out / "last.pt"), model, args.region, dict(data_cfg), {"epoch": args.epochs - 1})
    print(f"best score {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
