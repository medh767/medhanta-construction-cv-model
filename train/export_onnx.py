#!/usr/bin/env python3
"""Export the chosen RF-DETR checkpoint to ONNX at a fixed input size (review R7).

  python train/export_onnx.py --weights runs/final/model.pth --out runs/final --resolution 1024
-> runs/final/model.onnx (the CPU product runs this; eval/evaluate.py compare checks it against torch)
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--name", default="model.onnx")
    args = ap.parse_args()
    from rfdetr import RFDETR

    model = RFDETR.from_checkpoint(args.weights, trust_checkpoint=True)  # our own run output
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(model.export(output_dir=str(out), format="onnx", shape=(args.resolution, args.resolution),
                             batch_size=1, verbose=False, output_name=Path(args.name).stem))
    dst = out / args.name
    if path.resolve() != dst.resolve():  # older naming: keep the file where rfdetr wrote it, point to it
        dst = path
    (out / "onnx_path.txt").write_text(str(dst) + "\n")
    print(f"exported {args.weights} -> {dst} ({dst.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
