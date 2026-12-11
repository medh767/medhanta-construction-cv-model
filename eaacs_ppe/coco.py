"""Our COCO flavour (docs/DATASET-SCHEMA.md): helpers to build, read and write it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import load_classes

# Image attributes from the plan (section 5) with the default used for public data.
IMAGE_ATTR_DEFAULTS: dict[str, Any] = {
    "source": "other_public",
    "source_id": None,  # our sources.yaml id, e.g. roboflow_css
    "licence": "other",
    "commercial_use_ok": "no",
    "site_id": None,  # split key; filled by converter (source + group) or by own labelling
    "site_type": "other",
    "region": "other",
    "camera_view": None,
    "time_of_day": None,
    "lighting": None,
    "weather": None,
    "crowd_level": None,
    "split": None,
    "annotator_id": None,
    "review_status": "draft",
    # --- our additions for training on mixed sources ---
    "labelled_categories": [],  # category ids labelled EXHAUSTIVELY in this image
    "pseudo_labelled_categories": [],  # category ids filled by a teacher
    "status_hints": [],  # [{"bbox": [x,y,w,h], "item": "vest", "status": "not_worn"}]
}

PERSON_ATTR_KEYS = [
    "person_id", "occlusion", "truncated", "distance", "posture", "at_height", "activity", "clothing",
    "visible_head", "visible_eyes", "visible_ears", "visible_nose_mouth", "visible_torso", "visible_hands",
    "visible_feet", "helmet_status", "footwear_status", "vest_status", "harness_status", "eye_status",
    "ear_status", "mask_status", "gloves_status",
]
ITEM_ATTR_KEYS = ["item_id", "person_id", "occlusion", "worn_correctly", "subtype", "colour"]


class CocoBuilder:
    def __init__(self, info: dict[str, Any] | None = None):
        cc = load_classes()
        self.data: dict[str, Any] = {
            "info": info or {},
            "licenses": [],
            "categories": cc.coco_categories(),
            "images": [],
            "annotations": [],
        }
        self._next_img = 1
        self._next_ann = 1

    def add_image(self, file_name: str, width: int, height: int, **attrs: Any) -> int:
        img = {"id": self._next_img, "file_name": file_name, "width": int(width), "height": int(height)}
        for k, v in IMAGE_ATTR_DEFAULTS.items():
            img[k] = attrs.pop(k, v if not isinstance(v, list) else list(v))
        img.update(attrs)
        self.data["images"].append(img)
        self._next_img += 1
        return img["id"]

    def add_annotation(self, image_id: int, category_id: int, bbox_xywh: list[float], *,
                       iscrowd: int = 0, attributes: dict[str, Any] | None = None, **extra: Any) -> int:
        x, y, w, h = (float(v) for v in bbox_xywh)
        ann = {
            "id": self._next_ann, "image_id": image_id, "category_id": int(category_id),
            "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)], "area": round(w * h, 2),
            "iscrowd": int(iscrowd), "attributes": attributes or {},
        }
        ann.update(extra)
        self.data["annotations"].append(ann)
        self._next_ann += 1
        return ann["id"]

    def save(self, path: str | Path) -> None:
        save_coco(self.data, path)


def load_coco(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_coco(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    tmp.replace(path)


def index_annotations(data: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = {img["id"]: [] for img in data["images"]}
    for a in data["annotations"]:
        out.setdefault(a["image_id"], []).append(a)
    return out


def clip_bbox(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> list[float] | None:
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(img_w), x + w), min(float(img_h), y + h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]
