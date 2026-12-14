"""Load configs/classes.yaml and configs/sources.yaml and map raw class names."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from . import CONFIG_DIR

STATUSES = ("worn", "not_worn", "not_visible")
WORN, NOT_WORN, NOT_VISIBLE = STATUSES


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass(frozen=True)
class Mapped:
    """Result of mapping one raw class name."""

    kind: str  # "category" | "hint" | "drop" | "ignore" (iscrowd box of `category`: greyed in train, ignored in eval)
    category: str | None = None  # our category name when kind == "category"
    item: str | None = None  # item when kind == "hint"
    status: str | None = None  # status when kind == "hint"


@dataclass
class ClassConfig:
    categories: list[dict[str, Any]]
    items: dict[str, dict[str, Any]]
    regions: dict[str, dict[str, Any]]
    default_mapping: dict[str, str]
    statuses: list[str] = field(default_factory=lambda: list(STATUSES))
    teacher_groups: dict[str, list[str]] = field(default_factory=dict)

    @property
    def name_to_id(self) -> dict[str, int]:
        return {c["name"]: c["id"] for c in self.categories}

    @property
    def id_to_name(self) -> dict[int, str]:
        return {c["id"]: c["name"] for c in self.categories}

    def coco_categories(self) -> list[dict[str, Any]]:
        return [{"id": c["id"], "name": c["name"], "supercategory": "ppe" if c["item"] else "person"}
                for c in self.categories]

    def item_of_category(self, name: str) -> tuple[str | None, str | None]:
        """Return (item, polarity) for a category name, e.g. no_helmet -> (helmet, negative)."""
        for c in self.categories:
            if c["name"] == name:
                return c["item"], c["polarity"]
        raise KeyError(name)

    def map_raw(self, raw: str, overrides: dict[str, str] | None = None) -> Mapped:
        """Map a raw dataset class name to our label space.

        Lookup order: per-source override (exact, then case-insensitive), then the
        default table (case-insensitive). Unknown names are dropped.
        """
        key = raw.strip()
        table: dict[str, str] = {}
        if overrides:
            table.update({k.strip().lower(): v for k, v in overrides.items()})
        value = table.get(key.lower())
        if value is None and key in self.name_to_id:
            value = key  # already one of our names (own data, re-imports)
        if value is None:
            value = {k.lower(): v for k, v in self.default_mapping.items()}.get(key.lower(), "drop")
        return parse_mapping_value(value, self.name_to_id)

    def is_explicit(self, raw: str, overrides: dict[str, str] | None = None) -> bool:
        """True when a raw name has a decided mapping (per-source map, default table or our own name).

        A raw class that is dropped only because nobody mapped it is "unmapped": preflight stops on it.
        """
        key = raw.strip().lower()
        return (key in {k.strip().lower() for k in (overrides or {})}
                or raw.strip() in self.name_to_id
                or key in {k.lower() for k in self.default_mapping})


def parse_source_classes(text: str, name_to_id: dict[str, int]) -> dict[str, set[int]]:
    """'srcA:gloves+no_gloves;srcB:safety_shoes' -> {srcA: {10, 12}, srcB: {3}} (probation class limits)."""
    out: dict[str, set[int]] = {}
    for part in [x for x in (text or "").split(";") if x.strip()]:
        sid, names = part.split(":", 1)
        out[sid.strip()] = {name_to_id[n.strip()] for n in names.split("+") if n.strip()}
    return out


def effective_labelled(img: dict[str, Any], limits: dict[str, set[int]]) -> set[int]:
    """Human-labelled category ids of an image after the per-source class limit (if any)."""
    lab = set(img.get("labelled_categories", []))
    lim = limits.get(img.get("source_id"))
    return lab & lim if lim is not None else lab


def load_class_map_overrides(path: str | Path | None) -> dict[str, dict[str, str]]:
    """{source_id: {raw: target}} decided on the GPU box (scripts/audit_labels.py), applied over sources.yaml."""
    if not path or not Path(path).exists():
        return {}
    data = _load_yaml(Path(path))
    return {str(k): {str(r): str(t) for r, t in (v or {}).items()} for k, v in data.items()}


def parse_mapping_value(value: str, valid_names: dict[str, int] | set[str]) -> Mapped:
    value = str(value).strip()
    if value == "drop":
        return Mapped("drop")
    if value.startswith("ignore:"):
        cat = value.split(":", 1)[1]
        if cat not in valid_names:
            raise ValueError(f"unknown target category in {value!r}")
        return Mapped("ignore", category=cat)
    if value.startswith("hint:"):
        _, item, status = value.split(":")
        if status not in STATUSES:
            raise ValueError(f"bad hint status in {value!r}")
        return Mapped("hint", item=item, status=status)
    if value not in valid_names:
        raise ValueError(f"unknown target category {value!r}")
    return Mapped("category", category=value)


@lru_cache(maxsize=4)
def load_classes(path: str | None = None) -> ClassConfig:
    data = _load_yaml(Path(path) if path else CONFIG_DIR / "classes.yaml")
    return ClassConfig(
        categories=data["categories"],
        items=data["items"],
        regions=data["regions"],
        default_mapping=data.get("default_mapping", {}),
        statuses=data.get("statuses", list(STATUSES)),
        teacher_groups=data.get("teacher_groups", {}),
    )


def load_sources(path: str | None = None) -> dict[str, dict[str, Any]]:
    """Return {source_id: source_dict} from configs/sources.yaml."""
    data = _load_yaml(Path(path) if path else CONFIG_DIR / "sources.yaml")
    out = {}
    for s in data.get("sources", []):
        out[s["id"]] = s
    return out


def load_zones(path: str | None = None) -> dict[str, Any]:
    return _load_yaml(Path(path) if path else CONFIG_DIR / "zones.yaml")
