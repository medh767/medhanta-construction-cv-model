"""Stage D: turn detector + crop classifier + keypoint visibility into one
status per worker and item (worn / not_worn / not_visible), vote over a short
time window per track, and apply the zone rule table.

Pure Python on purpose: it is the part with the business rules, so it is unit
tested without a GPU (tests/test_fusion.py).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from .config import NOT_VISIBLE, NOT_WORN, WORN
from .keypoints import Box, box_ioa

# body part used for visibility, per item
ITEM_VIS_PART = {
    "helmet": "head",
    "footwear": "feet",
    "vest": "torso",
    "harness": "torso",
    "eye": "eyes",
    "ear": "ears",
    "mask": "nose_mouth",
    "gloves": "hands",
}

# crop region used to attach detector boxes to a worker, per item
ITEM_REGION = {
    "helmet": "head", "eye": "head", "ear": "head", "mask": "head",
    "vest": "torso", "harness": "torso", "footwear": "feet", "gloves": "hands",
}


@dataclass
class FusionParams:
    det_weight: float = 0.9  # trust in detector score (noisy-OR weight)
    crop_weight: float = 0.9  # trust in crop classifier probability
    worn_thr: float = 0.5  # evidence needed to say worn
    not_worn_thr: float = 0.5  # evidence needed to say not_worn from a negative signal
    absent_thr: float = 0.15  # "no positive at all" level for items without a negative class
    vis_thr: float = 0.4  # part visibility needed before not_worn is allowed
    attach_ioa: float = 0.5  # share of an item box that must lie in the region
    # smallest person height (px) at which absence of an item may count as not_worn
    min_person_px: dict[str, int] = field(default_factory=lambda: {
        "helmet": 40, "vest": 40, "footwear": 80, "harness": 60,
        "mask": 80, "eye": 100, "ear": 100, "gloves": 100,
    })


@dataclass
class ItemEvidence:
    det_pos: float = 0.0  # best positive detector score attached (e.g. helmet)
    det_neg: float = 0.0  # best negative detector score attached (e.g. no_helmet)
    crop: tuple[float, float, float] | None = None  # classifier probs (worn, not_worn, not_visible)
    visibility: float = 0.0  # 0..1 from keypoints


def _noisy_or(*vals: float) -> float:
    p = 1.0
    for v in vals:
        p *= 1.0 - max(0.0, min(1.0, v))
    return 1.0 - p


def decide_item(item: str, ev: ItemEvidence, person_h: float, has_negative_class: bool,
                params: FusionParams | None = None) -> tuple[str, float]:
    """Return (status, confidence) for one item of one worker in one frame."""
    p = params or FusionParams()
    crop_w = ev.crop[0] if ev.crop else 0.0
    crop_n = ev.crop[1] if ev.crop else 0.0
    crop_nv = ev.crop[2] if ev.crop else 0.0

    worn_ev = _noisy_or(p.det_weight * ev.det_pos, p.crop_weight * crop_w)
    not_ev = _noisy_or(p.det_weight * ev.det_neg, p.crop_weight * crop_n)
    visible = ev.visibility >= p.vis_thr and crop_nv < 0.5

    if worn_ev >= p.worn_thr and worn_ev >= not_ev:
        return WORN, round(worn_ev, 3)
    if not visible:
        return NOT_VISIBLE, round(max(1.0 - ev.visibility, crop_nv), 3)
    if not_ev >= p.not_worn_thr:
        return NOT_WORN, round(not_ev, 3)
    # Absence rule: visible part, no positive evidence, worker big enough.
    # Used when the detector has no negative class for the item (vest, gloves
    # ...) or a crop classifier looked at the part. For helmet/footwear without
    # a crop, the detector's own no_helmet / improper_footwear must speak.
    big_enough = person_h >= p.min_person_px.get(item, 80)
    if big_enough and worn_ev < p.absent_thr and (ev.crop is not None or not has_negative_class):
        return NOT_WORN, round(0.8 * (1.0 - worn_ev), 3)  # lower confidence than a direct negative
    return NOT_VISIBLE, round(1.0 - max(worn_ev, not_ev), 3)


def attach_items_to_workers(
    item_dets: list[dict[str, Any]],
    workers: list[dict[str, Any]],
    category_item: dict[str, tuple[str | None, str | None]],
    attach_ioa: float = 0.5,
) -> None:
    """Give each detector item box to at most one worker, in place.

    item_dets: [{"box": (x1,y1,x2,y2), "category": "helmet", "score": 0.9}, ...]
    workers:   [{"regions": {"head": [box], ...}, "evidence": {item: ItemEvidence}}, ...]
    category_item: category name -> (item, polarity), from ClassConfig.item_of_category.
    The box goes to the worker whose matching region contains most of it.
    """
    for det in item_dets:
        item, polarity = category_item.get(det["category"], (None, None))
        if item is None:
            continue
        region = ITEM_REGION[item]
        best, best_ioa = None, attach_ioa
        for w in workers:
            for rbox in w["regions"].get(region, []):
                ioa = box_ioa(det["box"], rbox)
                if ioa >= best_ioa:
                    best, best_ioa = w, ioa
        if best is None:
            continue
        ev: ItemEvidence = best["evidence"][item]
        if polarity == "positive":
            ev.det_pos = max(ev.det_pos, det["score"])
        else:
            ev.det_neg = max(ev.det_neg, det["score"])


class TrackVoter:
    """Majority vote per track and item over the last `window_s` seconds.

    A frame says worn / not_worn / not_visible with a confidence. Over the window:
      - fewer than `min_visible` visible frames  -> not_visible
      - weighted not_worn share >= `not_worn_share` -> not_worn
      - weighted worn share >= 0.5               -> worn
      - otherwise                                -> not_visible (needs a person to check)
    """

    def __init__(self, window_s: float = 2.0, min_visible: int = 3, not_worn_share: float = 0.6):
        self.window_s = window_s
        self.min_visible = min_visible
        self.not_worn_share = not_worn_share
        self._hist: dict[int, deque] = defaultdict(deque)

    def add(self, track_id: int, t: float, statuses: dict[str, tuple[str, float]]) -> None:
        h = self._hist[track_id]
        h.append((t, statuses))
        while h and t - h[0][0] > self.window_s:
            h.popleft()

    def decide(self, track_id: int) -> dict[str, tuple[str, float]]:
        h = self._hist.get(track_id)
        if not h:
            return {}
        items = {k for _, s in h for k in s}
        out = {}
        for item in items:
            w = n = 0.0
            visible = 0
            for _, s in h:
                if item not in s:
                    continue
                st, conf = s[item]
                if st == WORN:
                    w += conf
                    visible += 1
                elif st == NOT_WORN:
                    n += conf
                    visible += 1
            if visible < self.min_visible or (w + n) == 0:
                out[item] = (NOT_VISIBLE, 0.0)
                continue
            share_n = n / (w + n)
            if share_n >= self.not_worn_share:
                out[item] = (NOT_WORN, round(share_n, 3))
            elif share_n <= 0.5:
                out[item] = (WORN, round(1 - share_n, 3))
            else:
                out[item] = (NOT_VISIBLE, round(share_n, 3))
        return out

    def drop_stale(self, now: float, max_age_s: float = 10.0) -> None:
        for tid in [k for k, h in self._hist.items() if not h or now - h[-1][0] > max_age_s]:
            del self._hist[tid]


# ---- zone rules ---------------------------------------------------------------

def point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def zone_of(box: Box, img_w: int, img_h: int, zones: list[dict[str, Any]], default: str = "general") -> str:
    """Zone containing the worker's feet point (bottom centre of the box).

    Zone polygons are in 0..1 image coordinates. Later zones win, so put
    small special zones (welding bay) after big ones (whole site).
    """
    fx = (box[0] + box[2]) / 2 / img_w
    fy = box[3] / img_h
    found = default
    for z in zones:
        if point_in_polygon(fx, fy, z["polygon"]):
            found = z["name"]
    return found


def zone_decision(statuses: dict[str, tuple[str, float]], required: list[str]) -> dict[str, Any]:
    """compliant / non_compliant / needs_check for the items required in a zone."""
    missing = [i for i in required if statuses.get(i, (NOT_VISIBLE, 0))[0] == NOT_WORN]
    unseen = [i for i in required if statuses.get(i, (NOT_VISIBLE, 0))[0] == NOT_VISIBLE]
    if missing:
        decision = "non_compliant"
    elif unseen:
        decision = "needs_check"
    else:
        decision = "compliant"
    return {"decision": decision, "missing": missing, "not_visible": unseen}
