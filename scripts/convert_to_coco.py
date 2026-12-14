#!/usr/bin/env python3
"""Convert one downloaded source into our COCO schema (docs/DATASET-SCHEMA.md).

Reads the source entry in configs/sources.yaml (format, class_map, labels,
licence ...) and the files under data/raw/<source_id>/ written by the
download scripts. Writes data/coco/<source_id>.json. Images are NOT copied:
file_name is relative to --raw-root, e.g. "roboflow_css/train/abc.jpg".

Supported input formats (sources.yaml `format`):
  coco      one or more *_annotations.coco.json / instances_*.json files
            (Roboflow COCO export, HF keremberke mirrors)
  yolo      data.yaml with `names` + images/ and labels/ folders (any depth)
  voc       Pascal VOC xml files (Annotations/*.xml) next to images
  fiftyone  FiftyOne export with samples.json (Voxel51 HF mirrors)

Every image gets: source, source_id, licence, commercial_use_ok, site_id,
labelled_categories (ids the source labels exhaustively) and status_hints
(e.g. "NO-Safety Vest" boxes, which say "vest not worn" for that person).

Class report (review R5): data/coco_reports/<id>.json lists every raw class with
its box count and target, and which raw classes were dropped only because nobody
mapped them ("unknown": preflight stops the run on these). Dropped boxes are kept
in data/coco_reports/<id>.dropped.json for the audit contact sheets and the
helmet-box check. data/class_map_overrides.yaml ({source_id: {raw: target}},
written by scripts/audit_labels.py) is applied over the sources.yaml class_map.

Usage:
  python scripts/convert_to_coco.py --source roboflow_css
  python scripts/convert_to_coco.py --all            # every source present in data/raw
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.coco import IMAGE_ATTR_DEFAULTS, CocoBuilder, clip_bbox  # noqa: E402
from eaacs_ppe.config import load_class_map_overrides, load_classes, load_sources  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RF_SUFFIX = re.compile(r"_(jpg|jpeg|png|bmp)\.rf\.[0-9a-f]+$", re.I)
TRAILING_NUM = re.compile(r"[_\-\s]*(frame)?[_\-\s]*\d+$", re.I)


def site_key(source_id: str, rel_path: str, group_regex: str | None = None) -> str:
    """Split key for public data.

    Public sets have no site ids. Frames of one video / one shoot must stay in
    one split, so we group by the original file stem: Roboflow's
    `_jpg.rf.<hash>` suffix and trailing frame numbers are removed
    ("site7_cam2_000123_jpg.rf.ab12" -> "site7_cam2"). A source may give its
    own `group_regex` (first capture group = key).
    """
    stem = Path(rel_path).stem
    if group_regex:
        m = re.search(group_regex, rel_path)
        if m:
            return f"{source_id}:{m.group(1)}"
    stem = RF_SUFFIX.sub("", stem)
    base = TRAILING_NUM.sub("", stem) or stem
    return f"{source_id}:{base.lower()}"


class Converter:
    def __init__(self, source: dict, raw_root: Path, extra_map: dict[str, str] | None = None):
        self.src = source
        self.sid = source["id"]
        self.raw_root = raw_root
        self.base = raw_root / self.sid
        self.cc = load_classes()
        self.overrides = {str(k): str(v) for k, v in (source.get("class_map") or {}).items()}
        if extra_map:  # decided on the GPU box (audit), wins over sources.yaml
            low = {k.lower(): k for k in self.overrides}
            for k, v in extra_map.items():
                self.overrides.pop(low.get(k.lower(), k), None)
                self.overrides[k] = v
        self.extra_map = dict(extra_map or {})
        self.labelled = sorted(self.cc.name_to_id[n] for n in source.get("labels", []))
        # licence read from the download itself (scripts/check_licences.py) settles "unverified"
        chk = self.base / "LICENCE_CHECK.json"
        if source.get("commercial_use_ok") == "unverified" and chk.exists():
            found = json.loads(chk.read_text())
            source = self.src = dict(source, commercial_use_ok=bool(found.get("commercial_use_ok")),
                                     licence_short=found.get("licence_short") or "unknown")
        self.out = CocoBuilder(info={"source_id": self.sid, "licence": source.get("licence"),
                                     "url": source.get("url")})
        self.unmapped: Counter = Counter()
        self.unknown: Counter = Counter()
        self.mapped: Counter = Counter()
        self.target: dict[str, str] = {}
        self.dropped_boxes: list[list] = []

    # -- helpers -----------------------------------------------------------------
    def _image_attrs(self, rel: str) -> dict:
        s = self.src
        return {
            "source": s.get("source_group", "other_public"),
            "source_id": self.sid,
            "licence": s.get("licence_short", s.get("licence", "other")),
            "commercial_use_ok": "yes" if s.get("commercial_use_ok") is True else "no",
            "site_id": site_key(self.sid, rel, s.get("group_regex")),
            "site_type": s.get("site_type", "other"),
            "region": s.get("region", "other"),
            "review_status": "draft",
            "labelled_categories": list(self.labelled),
            "status_hints": [],
            "orig_split": None,
        }

    def _add_box(self, image_id: int, img: dict, raw_name: str, x: float, y: float, w: float, h: float,
                 attributes: dict | None = None, iscrowd: int = 0) -> None:
        m = self.cc.map_raw(raw_name, self.overrides)
        box = clip_bbox(x, y, w, h, img["width"], img["height"])
        if box is None:
            return
        if m.kind == "drop":
            self.unmapped[raw_name] += 1
            if not self.cc.is_explicit(raw_name, self.overrides):
                self.unknown[raw_name] += 1
            self.dropped_boxes.append([img["file_name"], raw_name, [round(v, 2) for v in box]])
            return
        self.mapped[raw_name] += 1
        if m.kind == "ignore":  # label meaning cannot be trusted: keep the region as an ignore box
            self.target[raw_name] = f"ignore:{m.category}"
            attrs = dict(attributes or {})
            attrs.setdefault("raw_class", raw_name)
            self.out.add_annotation(image_id, self.cc.name_to_id[m.category], box,
                                    iscrowd=1, attributes=attrs, pseudo=False)
            return
        self.target[raw_name] = m.category if m.kind == "category" else f"hint:{m.item}:{m.status}"
        if m.kind == "hint":
            img["status_hints"].append({"bbox": [round(v, 2) for v in box], "item": m.item, "status": m.status})
            return
        attrs = dict(attributes or {})
        attrs.setdefault("raw_class", raw_name)
        self.out.add_annotation(image_id, self.cc.name_to_id[m.category], box,
                                iscrowd=iscrowd, attributes=attrs, pseudo=False)

    def _new_image(self, path: Path, width: int | None = None, height: int | None = None) -> tuple[int, dict]:
        rel = path.relative_to(self.raw_root).as_posix()
        if not width or not height:
            with Image.open(path) as im:
                width, height = im.size
        attrs = self._image_attrs(rel)
        parts = {p.lower() for p in path.relative_to(self.base).parts[:-1]}
        for sp in ("train", "valid", "val", "test"):
            if sp in parts:
                attrs["orig_split"] = "valid" if sp == "val" else sp
        iid = self.out.add_image(rel, width, height, **attrs)
        return iid, self.out.data["images"][-1]

    # -- formats -----------------------------------------------------------------
    def convert_coco(self) -> None:
        files = sorted(self.base.rglob("_annotations.coco.json")) + sorted(self.base.rglob("instances_*.json"))
        if not files:
            raise SystemExit(f"{self.sid}: no COCO json found under {self.base}")
        for jf in files:
            data = json.loads(jf.read_text(encoding="utf-8"))
            cats = {c["id"]: c["name"] for c in data["categories"]}
            by_img: dict[int, list] = {}
            for a in data.get("annotations", []):
                by_img.setdefault(a["image_id"], []).append(a)
            img_dir = jf.parent
            alt_dirs = [img_dir, img_dir / "images", img_dir.parent / "images" / jf.stem.replace("instances_", "")]
            for im in data["images"]:
                path = next((d / im["file_name"] for d in alt_dirs if (d / im["file_name"]).exists()), None)
                if path is None:
                    continue
                iid, img = self._new_image(path, im.get("width"), im.get("height"))
                # Own data labelled to our schema carries its own image fields
                # (site_id, lighting, review_status ...): keep them.
                for k in IMAGE_ATTR_DEFAULTS:
                    if k in im and k not in ("source_id",) and im[k] not in (None, [], ""):
                        img[k] = im[k]
                for a in by_img.get(im["id"], []):
                    x, y, w, h = a["bbox"]
                    self._add_box(iid, img, cats.get(a["category_id"], str(a["category_id"])), x, y, w, h,
                                  attributes=a.get("attributes"), iscrowd=a.get("iscrowd", 0))

    def convert_yolo(self) -> None:
        yamls = sorted(self.base.rglob("data.yaml")) + sorted(self.base.rglob("*.yaml"))
        names = None
        for yf in yamls:
            d = yaml.safe_load(yf.read_text(encoding="utf-8")) or {}
            if "names" in d:
                names = d["names"]
                break
        if names is None:
            raise SystemExit(f"{self.sid}: no YOLO yaml with `names` under {self.base}")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=int)]
        for path in sorted(p for p in self.base.rglob("*") if p.suffix.lower() in IMG_EXT):
            parts = list(path.parts)
            if "images" not in parts:
                continue
            i = len(parts) - 1 - parts[::-1].index("images")
            label = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            iid, img = self._new_image(path)
            if not label.exists():
                continue  # image with no objects: still useful as a negative
            W, H = img["width"], img["height"]
            for line in label.read_text(encoding="utf-8").splitlines():
                vals = line.split()
                if len(vals) < 5:
                    continue
                cls = int(float(vals[0]))
                if len(vals) == 5:
                    cx, cy, w, h = (float(v) for v in vals[1:5])
                else:  # polygon label: take its bounding box
                    xs, ys = [float(v) for v in vals[1::2]], [float(v) for v in vals[2::2]]
                    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                    w, h = max(xs) - min(xs), max(ys) - min(ys)
                raw = names[cls] if cls < len(names) else str(cls)
                self._add_box(iid, img, raw, (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H)

    def convert_voc(self) -> None:
        xmls = sorted(self.base.rglob("*.xml"))
        if not xmls:
            raise SystemExit(f"{self.sid}: no VOC xml under {self.base}")
        images = {p.stem: p for p in self.base.rglob("*") if p.suffix.lower() in IMG_EXT}
        for xf in xmls:
            root = ET.parse(xf).getroot()
            fname = (root.findtext("filename") or xf.stem).strip()
            path = images.get(Path(fname).stem) or images.get(xf.stem)
            if path is None:
                continue
            size = root.find("size")
            w = int(float(size.findtext("width"))) if size is not None and size.findtext("width") else None
            h = int(float(size.findtext("height"))) if size is not None and size.findtext("height") else None
            iid, img = self._new_image(path, w or None, h or None)
            for obj in root.findall("object"):
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
                x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
                self._add_box(iid, img, obj.findtext("name").strip(), x1, y1, x2 - x1, y2 - y1)

    def convert_fiftyone(self) -> None:
        sj = next(iter(self.base.rglob("samples.json")), None)
        if sj is None:
            raise SystemExit(f"{self.sid}: no samples.json under {self.base}")
        field = self.src.get("fiftyone_field", "ground_truth")
        data = json.loads(sj.read_text(encoding="utf-8"))
        for s in data.get("samples", []):
            path = sj.parent / s["filepath"]
            if not path.exists():
                continue
            iid, img = self._new_image(path)
            W, H = img["width"], img["height"]
            for d in (s.get(field) or {}).get("detections", []):
                x, y, w, h = d["bounding_box"]  # relative 0..1
                self._add_box(iid, img, d["label"], x * W, y * H, w * W, h * H)

    def run(self, out_dir: Path, reports_dir: Path | None = None) -> Path:
        fmt = self.src["format"]
        getattr(self, f"convert_{fmt}")()
        out = out_dir / f"{self.sid}.json"
        self.out.save(out)
        reports_dir = reports_dir or out_dir.parent / "coco_reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / f"{self.sid}.json").write_text(json.dumps({
            "id": self.sid, "images": len(self.out.data["images"]), "boxes": len(self.out.data["annotations"]),
            "commercial_use_ok": self.src.get("commercial_use_ok"), "licence": self.src.get("licence_short"),
            "mapped": {k: {"boxes": n, "target": self.target[k]} for k, n in sorted(self.mapped.items())},
            "dropped": dict(sorted(self.unmapped.items())), "unknown": dict(sorted(self.unknown.items())),
            "box_overrides": self.extra_map,
        }, indent=1))
        (reports_dir / f"{self.sid}.dropped.json").write_text(json.dumps(self.dropped_boxes))
        n_img = len(self.out.data["images"])
        n_ann = len(self.out.data["annotations"])
        n_hint = sum(len(i["status_hints"]) for i in self.out.data["images"])
        print(f"{self.sid}: {n_img} images, {n_ann} boxes, {n_hint} status hints -> {out}")
        print(f"  mapped: {dict(self.mapped)}")
        if self.unmapped:
            print(f"  dropped: {dict(self.unmapped)}  (add to class_map in sources.yaml if wanted)")
        if self.unknown:
            print(f"  UNMAPPED raw classes (no decision yet): {dict(self.unknown)}")
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", help="source id from configs/sources.yaml (repeatable)")
    ap.add_argument("--all", action="store_true", help="convert every source that has a data/raw/<id> folder")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--out-dir", default="data/coco")
    ap.add_argument("--sources-yaml", default=None)
    ap.add_argument("--reports-dir", default=None, help="default <out-dir>/../coco_reports")
    ap.add_argument("--overrides", default="data/class_map_overrides.yaml",
                    help="class_map decisions made on the GPU box (scripts/audit_labels.py); applied if present")
    args = ap.parse_args()

    sources = load_sources(args.sources_yaml)
    raw_root = Path(args.raw_root)
    ids = args.source or []
    if args.all:
        ids = [sid for sid in sources if (raw_root / sid).is_dir()]
    if not ids:
        ap.error("give --source <id> or --all")
    extra = load_class_map_overrides(args.overrides)
    for sid, m in extra.items():
        print(f"{sid}: class_map overrides from {args.overrides}: {m}")
    for sid in ids:
        if sid not in sources:
            raise SystemExit(f"unknown source {sid!r}; see configs/sources.yaml")
        Converter(sources[sid], raw_root, extra.get(sid)).run(
            Path(args.out_dir), Path(args.reports_dir) if args.reports_dir else None)


if __name__ == "__main__":
    main()
