"""Body-part crop regions from COCO-17 keypoints (RTMPose output).

All boxes are (x1, y1, x2, y2) in image pixels. Keypoints are a list of 17
(x, y) pairs and a list of 17 scores (RTMPose SimCC confidence, roughly 0..1).
"""

from __future__ import annotations

from collections.abc import Sequence

# COCO-17 keypoint order.
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16

HEAD_KPTS = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)
TORSO_KPTS = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)

# Keypoints that must be visible for a body part to count as visible
# (feeds visible_head ... visible_feet in the schema).
VISIBILITY_KPTS = {
    "head": HEAD_KPTS,
    "eyes": (L_EYE, R_EYE),
    "ears": (L_EAR, R_EAR),
    "nose_mouth": (NOSE,),
    "torso": TORSO_KPTS,
    "hands": (L_WRIST, R_WRIST),
    "feet": (L_ANKLE, R_ANKLE),
}

Box = tuple[float, float, float, float]


def _vis(scores: Sequence[float], idx: int, thr: float) -> bool:
    return scores[idx] >= thr


def part_visibility(scores: Sequence[float], thr: float = 0.3) -> dict[str, float]:
    """Return a 0..1 visibility score per body part (mean keypoint confidence).

    The fusion step treats a part as visible when this is >= its threshold.
    """
    out = {}
    for part, idxs in VISIBILITY_KPTS.items():
        vals = [float(scores[i]) for i in idxs]
        if part in ("eyes", "ears", "hands", "feet"):
            # one side is enough (people turn sideways)
            out[part] = max(vals)
        else:
            out[part] = sum(vals) / len(vals)
    return out


def _clip(box: Box, w: int, h: int) -> Box | None:
    x1, y1, x2, y2 = box
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(w), x2), min(float(h), y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (x1, y1, x2, y2)


def _square_around(cx: float, cy: float, side: float) -> Box:
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def person_scale(person_box: Box, kpts: Sequence[Sequence[float]], scores: Sequence[float], thr: float) -> float:
    """A length unit for the person: shoulder width if visible, else box height / 7."""
    if _vis(scores, L_SHOULDER, thr) and _vis(scores, R_SHOULDER, thr):
        dx = kpts[L_SHOULDER][0] - kpts[R_SHOULDER][0]
        dy = kpts[L_SHOULDER][1] - kpts[R_SHOULDER][1]
        sw = (dx * dx + dy * dy) ** 0.5
        if sw > 4:
            return sw
    return max(8.0, (person_box[3] - person_box[1]) / 7.0)


def region_boxes(
    person_box: Box,
    kpts: Sequence[Sequence[float]],
    scores: Sequence[float],
    img_w: int,
    img_h: int,
    thr: float = 0.3,
) -> dict[str, list[Box]]:
    """Crop boxes for head, torso, hands (one per visible wrist) and feet (one per visible ankle).

    The head box is generous (1.6 x shoulder width, shifted up) so it contains
    the helmet top, ears and chin. If no head keypoint is visible the top
    fifth of the person box is used, so a helmet seen from behind still gets a
    crop.
    """
    s = person_scale(person_box, kpts, scores, thr)
    px1, py1, px2, py2 = person_box
    out: dict[str, list[Box]] = {"head": [], "torso": [], "hands": [], "feet": []}

    head_pts = [kpts[i] for i in HEAD_KPTS if _vis(scores, i, thr)]
    if head_pts:
        cx = sum(p[0] for p in head_pts) / len(head_pts)
        cy = sum(p[1] for p in head_pts) / len(head_pts)
        side = 1.6 * s
        box = _square_around(cx, cy - 0.25 * side, side)
    else:
        ph = py2 - py1
        box = (px1, py1 - 0.05 * ph, px2, py1 + 0.2 * ph)
    if (c := _clip(box, img_w, img_h)) is not None:
        out["head"].append(c)

    torso_pts = [kpts[i] for i in TORSO_KPTS if _vis(scores, i, thr)]
    if len(torso_pts) >= 2:
        xs = [p[0] for p in torso_pts]
        ys = [p[1] for p in torso_pts]
        pad = 0.35 * s
        box = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        if max(ys) - min(ys) < 0.8 * s:  # hips not visible: extend down
            box = (box[0], box[1], box[2], box[1] + 2.2 * s)
        if (c := _clip(box, img_w, img_h)) is not None:
            out["torso"].append(c)

    for wrist, elbow in ((L_WRIST, L_ELBOW), (R_WRIST, R_ELBOW)):
        if not _vis(scores, wrist, thr):
            continue
        wx, wy = kpts[wrist]
        # the hand lies beyond the wrist along the forearm
        if _vis(scores, elbow, thr):
            ex, ey = kpts[elbow]
            wx, wy = wx + 0.35 * (wx - ex), wy + 0.35 * (wy - ey)
        if (c := _clip(_square_around(wx, wy, 0.8 * s), img_w, img_h)) is not None:
            out["hands"].append(c)

    for ankle in (L_ANKLE, R_ANKLE):
        if not _vis(scores, ankle, thr):
            continue
        ax, ay = kpts[ankle]
        side = 0.9 * s
        if (c := _clip((ax - side / 2, ay - 0.35 * side, ax + side / 2, ay + 0.65 * side), img_w, img_h)) is not None:
            out["feet"].append(c)

    return out


def box_iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_ioa(item: Box, region: Box) -> float:
    """Intersection over the ITEM area: how much of the item lies inside the region."""
    ix1, iy1 = max(item[0], region[0]), max(item[1], region[1])
    ix2, iy2 = min(item[2], region[2]), min(item[3], region[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = (item[2] - item[0]) * (item[3] - item[1])
    return inter / area if area > 0 else 0.0


def xywh_to_xyxy(b: Sequence[float]) -> Box:
    return (b[0], b[1], b[0] + b[2], b[1] + b[3])


def xyxy_to_xywh(b: Sequence[float]) -> list[float]:
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]
