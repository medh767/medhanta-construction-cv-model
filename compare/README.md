# Comparison only: YOLO26 vs RF-DETR

Ultralytics YOLO26 is **AGPL-3.0**. It is trained here only to compare accuracy on our
data. It must not go into the eAACS product without an Ultralytics Enterprise licence.
Install it in its own venv (`/workspace/venv-yolo`) so it never lands in the product env.

```bash
python3 -m venv --system-site-packages /workspace/venv-yolo
. /workspace/venv-yolo/bin/activate && pip install -q "ultralytics>=8.4" pycocotools
python compare/coco_to_yolo.py --coco data/core --out data/yolo_core
yolo detect train model=yolo26m.pt data=data/yolo_core/data.yaml imgsz=640 epochs=20 batch=-1 project=runs name=yolo26m_640
python compare/yolo_coco_eval.py --weights runs/yolo26m_640/weights/best.pt --coco data/core --split test
```

`yolo_coco_eval.py` scores YOLO with pycocotools on the same test split RF-DETR reports,
so the two mAP numbers are comparable.
