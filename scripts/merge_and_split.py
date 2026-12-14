#!/usr/bin/env python3
"""Merge converted sources, remove near-duplicate images, split by site/source.

Input : data/coco/<source_id>.json (from convert_to_coco.py and pseudo_label.py)
Output: <out>/{train,valid,test}/_annotations.coco.json + images (symlinks)
        This is the folder layout RF-DETR expects; D-FINE reads the same json
        files (see train/train_dfine.md).

Steps
 1. load sources (optionally only commercial_use_ok == yes: the product build).
    --no-pseudo: human labels only; --pseudo-dir DIR: <id>.pseudo.json from DIR
    replaces <id>.json (teacher round: data/coco, refinement round: data/coco_refine)
 2. perceptual hash (pHash, 64 bit) per image, cached in data/cache/phash.json
 3. near-duplicate clusters: Hamming distance <= --dup-dist (default 4),
    found with multi-index hashing (no O(n^2) loop). One image per cluster is
    kept: own_site > commercial OK > more labelled categories > bigger image
    (so the full-size copy wins over a 640x640 re-export, review R4) > more
    human boxes
 4. split by GROUP (site_id), never by image: frames of one site / video stay
    together. Groups are assigned per source, class-aware on HUMAN labels only
    (pseudo boxes never move the split). --drop-list leaves out images
    noise_check.py flagged. --test-sources / --val-sources hold out whole sources.
    Review R6:
    - --split-map FILE: the first merge writes {site_id: split}; every later
      merge (noise, teachers, clean, refinement) reads it, so an image never
      changes split between stages. New sites are assigned and added.
    - cross-source near-copies: a second pHash pass at distance <= --link-dist
      (default 10) links sites (it deletes nothing). A linked cluster that spans
      splits moves whole to test if it touches test, else to valid.
 5. write the split folders and split_report.json (boxes per class and split).
    --blank-ignore paints uncertain (iscrowd=1) boxes grey, TRAIN split only, and
    never a person box or a box that touches a kept label (review R1).
    --repeat-classes repeats train images holding rare classes (review O3).

Usage:
  python scripts/merge_and_split.py --out data/base --commercial-only --no-pseudo --split-map data/split_map.json
  python scripts/merge_and_split.py --out data/clean --commercial-only --pseudo-dir data/coco \
      --split-map data/split_map.json --blank-ignore --repeat-classes improper_footwear,gloves,no_gloves
  python scripts/merge_and_split.py --out data/merged --test-sources own_site_03,own_site_07
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.coco import load_coco, save_coco  # noqa: E402
from eaacs_ppe.config import effective_labelled, load_classes, parse_source_classes  # noqa: E402

SPLITS = ("train", "valid", "test")


# ---- perceptual hash -------------------------------------------------------------

def phash_int(path: Path) -> int:
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        h = imagehash.phash(im.convert("L"), hash_size=8)
    return int(str(h), 16)


def load_hashes(images: list[dict], raw_root: Path, cache_path: Path,
                hash_fn: Callable[[Path], int] | None = None) -> dict[str, int]:
    hash_fn = hash_fn or phash_int  # looked up at call time (tests replace phash_int)
    cache: dict[str, Any] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
    out: dict[str, int] = {}
    changed = 0
    for img in images:
        p = raw_root / img["file_name"]
        try:
            st = p.stat()
        except FileNotFoundError:
            continue
        key = f"{img['file_name']}|{st.st_size}|{int(st.st_mtime)}"
        if key not in cache:
            try:
                cache[key] = hash_fn(p)
            except Exception as e:  # unreadable image: skip it
                print(f"  skip unreadable {p}: {e}")
                continue
            changed += 1
        out[img["file_name"]] = cache[key]
    if changed:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    return out


# ---- near-duplicate clustering ---------------------------------------------------

def _bands(h: int, n_bands: int, bits: int = 64) -> list[tuple[int, int]]:
    size = -(-bits // n_bands)
    return [(i, (h >> (i * size)) & ((1 << size) - 1)) for i in range(n_bands)]


def near_duplicate_clusters(hashes: dict[str, int], max_dist: int = 4) -> list[list[str]]:
    """Clusters of keys whose hashes are within max_dist bits (transitively).

    Pigeonhole: two 64-bit hashes with <= d differing bits agree exactly on at
    least one of d+1 bands, so we only compare keys that share a band value.
    """
    keys = list(hashes)
    parent = list(range(len(keys)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, k in enumerate(keys):
        for band in _bands(hashes[k], max_dist + 1):
            buckets[band].append(idx)
    np = _numpy()
    for members in buckets.values():
        if len(members) < 2:
            continue
        if np is not None and len(members) > 64:
            for a, b in _close_pairs_np(np, [hashes[keys[m]] for m in members], max_dist):
                ra, rb = find(members[a]), find(members[b])
                if ra != rb:
                    parent[ra] = rb
            continue
        if len(members) > 2000:  # degenerate bucket (e.g. blank images): compare to first only
            members = members[:2000]
        for a_i in range(len(members)):
            a = members[a_i]
            for b in members[a_i + 1:]:
                if find(a) == find(b):
                    continue
                if bin(hashes[keys[a]] ^ hashes[keys[b]]).count("1") <= max_dist:
                    parent[find(a)] = find(b)
    groups: dict[int, list[str]] = defaultdict(list)
    for idx, k in enumerate(keys):
        groups[find(idx)].append(k)
    return [g for g in groups.values() if len(g) > 1]


def thin_cluster(order: list[str], hashes: dict[str, int], max_dist: int) -> set[str]:
    """Keys to drop from one transitive near-duplicate cluster.

    Greedy, in priority order: an image is dropped only when it is within max_dist bits of an image
    already kept. A chain of video frames (each close to the next, the ends far apart) keeps its
    distinct frames instead of collapsing to a single image (preflight 14 Dec 2026: 656 glove
    frames had become 1).
    """
    kept: list[int] = []
    drop: set[str] = set()
    for k in order:
        h = hashes[k]
        if any(bin(h ^ o).count("1") <= max_dist for o in kept):
            drop.add(k)
        else:
            kept.append(h)
    return drop


def parse_caps(text: str) -> dict[str, int]:
    """'srcA:4000,srcB:500' -> {'srcA': 4000, 'srcB': 500}."""
    out: dict[str, int] = {}
    for part in [x for x in (text or "").split(",") if x.strip()]:
        sid, n = part.rsplit(":", 1)
        out[sid.strip()] = int(n)
    return out


def cap_train_images(images: list[dict], split_of_site: dict[str, str], caps: dict[str, int]) -> list[dict]:
    """Keep at most caps[source] TRAIN images of a source (owner 14 Dec 2026: trim the redundant
    helmet-only images to cut GPU time). Deterministic (sha1 of the file name), so every merge of a
    run keeps the same images; valid/test and the split map are untouched."""
    if not caps:
        return images
    import hashlib
    ranked: dict[str, list[str]] = defaultdict(list)
    for i in images:
        if i.get("source_id") in caps and split_of_site.get(i["site_id"]) == "train":
            ranked[i["source_id"]].append(i["file_name"])
    drop: set[str] = set()
    for sid, names in ranked.items():
        names.sort(key=lambda n: hashlib.sha1(n.encode()).hexdigest())
        drop.update(names[caps[sid]:])
        print(f"train cap {sid}: {min(len(names), caps[sid])} of {len(names)} train images kept")
    return [i for i in images if i["file_name"] not in drop]


def _numpy():
    try:
        import numpy as np
    except ImportError:  # unit tests run without numpy
        return None
    return np


def _close_pairs_np(np, values: list[int], max_dist: int, chunk: int = 256):  # noqa: ANN001
    """Index pairs (i < j) of 64-bit hashes within max_dist bits, vectorised."""
    arr = np.array(values, dtype=np.uint64)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for start in range(0, len(arr), chunk):
        x = arr[start:start + chunk, None] ^ arr[None, :]
        pop = table[x.view(np.uint8)].reshape(x.shape[0], x.shape[1], 8).sum(axis=2)
        ii, jj = np.nonzero(pop <= max_dist)
        for i, j in zip(ii.tolist(), jj.tolist()):
            if start + i < j:
                yield start + i, j


def keep_priority(img: dict, n_boxes: int) -> tuple:
    """Which copy of a near-duplicate cluster is kept. n_boxes = HUMAN boxes (stable across rounds)."""
    return (
        img.get("source") == "own_site",
        img.get("commercial_use_ok") == "yes",
        len(img.get("labelled_categories", [])),
        int(img.get("width", 0)) * int(img.get("height", 0)),  # full-size copy wins (R4)
        n_boxes,
        img["file_name"],  # stable tie-break
    )


def human_boxes(anns: list[dict]) -> list[dict]:
    return [a for a in anns if not a.get("iscrowd") and not a.get("pseudo")]


# ---- group split -----------------------------------------------------------------

def _stable_hash(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def assign_splits(images: list[dict], ratios: tuple[float, float, float],
                  test_sources: set[str], val_sources: set[str],
                  anns_by_file: dict[str, list[dict]] | None = None) -> dict[str, str]:
    """Return {site_id: split}. Deterministic, per source, by group (site_id).

    With anns_by_file, the split is class-aware (iterative stratification): groups
    holding the rarest classes are placed first, each into the split whose
    per-class quota is furthest from full, so a rare class such as goggles is
    spread over train/valid/test instead of landing in one split by chance.
    Every class weighs the same, whatever its total, plus the image count.
    """
    by_source: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for img in images:
        vec = by_source[img["source_id"]][img["site_id"]]
        vec["__images__"] += 1
        if anns_by_file is not None:
            for a in human_boxes(anns_by_file.get(img["file_name"], [])):  # R6: human labels only
                vec[a["category_id"]] += 1
    out: dict[str, str] = {}
    for sid, groups in by_source.items():
        if sid in test_sources or sid in val_sources:
            for g in groups:
                out[g] = "test" if sid in test_sources else "valid"
            continue
        total: Counter = Counter()
        for vec in groups.values():
            total.update(vec)
        target = {s: {d: r * n for d, n in total.items()} for s, r in zip(SPLITS, ratios)}
        have = {s: Counter() for s in SPLITS}

        def rarest(vec: Counter) -> float:
            return min((total[d] for d in vec if d != "__images__"), default=float("inf"))

        order = sorted(groups.items(),
                       key=lambda kv: (rarest(kv[1]), -kv[1]["__images__"], _stable_hash(kv[0])))
        for g, vec in order:
            def need(s: str) -> float:
                # share of this split's quota still open, per class; rare classes weigh more
                return sum((n / total[d]) * (target[s][d] - have[s][d]) / (target[s][d] or 1)
                           for d, n in vec.items())
            # split with the largest weighted remaining quota; train wins ties
            split = max(SPLITS, key=lambda s: (need(s), s == "train"))
            out[g] = split
            have[split].update(vec)
    return out


def site_link_groups(file_clusters: list[list[str]], site_of_file: dict[str, str]) -> list[set[str]]:
    """Sites tied together by near-copy file clusters (transitively). Only groups of 2+ sites."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for cluster in file_clusters:
        sites = {site_of_file[f] for f in cluster if f in site_of_file}
        first = next(iter(sites), None)
        for s_ in sites:
            parent[find(s_)] = find(first)
    groups: dict[str, set[str]] = defaultdict(set)
    for s_ in parent:
        groups[find(s_)].add(s_)
    return [g for g in groups.values() if len(g) > 1]


def resolve_links(split_of_site: dict[str, str], groups: list[set[str]], fixed: set[str]) -> dict[str, int]:
    """Put each linked site group into one split, in place.

    A group that spans splits moves whole to the split holding most of its sites (ties: test, then
    valid, then train), so near-copies never straddle splits without pulling whole groups into test
    (preflight 14 Dec 2026: "any member in test -> all to test" left train at 65%). Sites in `fixed` (from an earlier split map) never move; members with no split
    yet (e.g. only dropped duplicates) take the group's split.
    """
    moved = unresolved = 0
    for g in groups:
        assigned = {split_of_site[s_] for s_ in g if s_ in split_of_site}
        if not assigned:
            continue
        fixed_splits = {split_of_site[s_] for s_ in g if s_ in fixed}
        if len(fixed_splits) > 1:
            unresolved += 1  # an earlier map already split this group; fixed sites never move
        pick = fixed_splits or assigned
        if len(pick) == 1:
            target = next(iter(pick))
        else:
            pool = [s_ for s_ in g if s_ in fixed] if fixed_splits else [s_ for s_ in g if s_ in split_of_site]
            votes = Counter(split_of_site[s_] for s_ in pool)
            rank = {"test": 0, "valid": 1, "train": 2}
            target = min(votes, key=lambda sp: (-votes[sp], rank.get(sp, 3)))
        for s_ in g:
            if s_ in fixed or split_of_site.get(s_) == target:
                continue
            if s_ in split_of_site:
                moved += 1
            split_of_site[s_] = target
    return {"link_groups": len(groups), "sites_moved": moved, "groups_unresolved": unresolved}


def load_split_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    return dict(json.loads(path.read_text())["sites"])


def save_split_map(path: Path, sites: dict[str, str], note: str) -> None:
    old = json.loads(path.read_text()) if path.exists() else {}
    history = old.get("history", [])
    history.append({"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "sites": len(sites), "note": note})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"history": history, "sites": dict(sorted(sites.items()))}))
    tmp.replace(path)


def _intersects(a: list[float], b: list[float]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return min(ax + aw, bx + bw) > max(ax, bx) and min(ay + ah, by + bh) > max(ay, by)


def boxes_to_blank(anns: list[dict], person_id: int) -> list[list[float]]:
    """Ignore boxes that may be painted grey (review R1).

    Never a person box (it would grey out the worker with his labelled helmet and shoes), and never
    a box that touches a kept (non-ignore) PPE label. Kept person boxes do not count: after the
    person teacher nearly every worker has one, and counting it would leave almost every unsure
    shoe / glove / vest box unblanked, i.e. trained as background (re-check B2).
    """
    kept = [a["bbox"] for a in anns if not a.get("iscrowd") and a["category_id"] != person_id]
    return [a["bbox"] for a in anns
            if a.get("iscrowd") and a["category_id"] != person_id and not any(_intersects(a["bbox"], k) for k in kept)]


def repeat_factors(classes_of: dict[str, set[int]], rare: set[int], target: float = 0.12,
                   cap: int = 4) -> dict[str, int]:
    """How often each train image is written (review O3): images holding a rare class are repeated so
    that class reaches about `target` of the images, at most `cap` times."""
    n = len(classes_of)
    fac: dict[int, int] = {}
    for c in rare:
        k = sum(1 for v in classes_of.values() if c in v)
        if k and k / n < target:
            fac[c] = max(1, min(cap, math.ceil(target * n / k - 1e-9)))
    return {f: max([fac.get(c, 1) for c in v] or [1]) for f, v in classes_of.items()}


# ---- writing ---------------------------------------------------------------------

def flat_name(file_name: str) -> str:
    return file_name.replace("/", "__")


def blank_regions(src: Path, dst: Path, boxes: list[list[float]]) -> None:
    from PIL import Image, ImageDraw

    with Image.open(src) as im:
        im = im.convert("RGB")
        d = ImageDraw.Draw(im)
        for x, y, w, h in boxes:
            d.rectangle([x, y, x + w, y + h], fill=(114, 114, 114))
        im.save(dst, quality=95)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco-dir", default="data/coco")
    ap.add_argument("--inputs", nargs="*", help="explicit json files (default: all in --coco-dir)")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--commercial-only", action="store_true", help="drop images with commercial_use_ok != yes")
    ap.add_argument("--exclude-sources", default="", help="comma list of source ids to leave out")
    ap.add_argument("--max-train", default="", help="'src:N,...' keep at most N train images of a source")
    ap.add_argument("--drop-list", action="append", default=[],
                    help="json list of raw file_names to leave out (noise_check.py flagged.json); repeatable")
    ap.add_argument("--test-sources", default="", help="comma list: whole sources go to test")
    ap.add_argument("--val-sources", default="", help="comma list: whole sources go to valid")
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    ap.add_argument("--dup-dist", type=int, default=4, help="max pHash Hamming distance for a duplicate")
    ap.add_argument("--min-side", type=int, default=320, help="plan: width and height >= 320")
    ap.add_argument("--no-person", action="store_true", help="drop the person class from the detector data")
    ap.add_argument("--source-classes", default="",
                    help="per-source class limit, e.g. 'srcA:gloves;srcB:safety_shoes+improper_footwear': "
                         "those sources give only these classes' boxes (probation sets)")
    ap.add_argument("--keep-classes", default="",
                    help="comma list (POC): keep only these classes' boxes, and only images that label one of "
                         "them; the category list stays whole so ids never shift")
    ap.add_argument("--blank-ignore", action="store_true",
                    help="paint iscrowd=1 (ignore) boxes grey in a copy of the image instead of a symlink")
    ap.add_argument("--min-pseudo-score", type=float, default=0.0,
                    help="drop pseudo boxes below this score (they were already filtered by pseudo_label.py)")
    ap.add_argument("--sources", default="", help="comma list: only these source ids (default: every json)")
    ap.add_argument("--no-pseudo", action="store_true", help="human labels only (ignore *.pseudo.json)")
    ap.add_argument("--pseudo-dir", default=None,
                    help="use <dir>/<id>.pseudo.json instead of <id>.json where it exists")
    ap.add_argument("--split-map", default=None,
                    help="json {site_id: split}: read if it exists, sites not in it are assigned and added")
    ap.add_argument("--link-dist", type=int, default=6,
                    help="pHash distance that LINKS sites across sources (same split); 0 = off")
    ap.add_argument("--repeat-classes", default="", help="comma list of rare classes to repeat in train (O3)")
    ap.add_argument("--repeat-target", type=float, default=0.12)
    ap.add_argument("--repeat-cap", type=int, default=4)
    args = ap.parse_args()

    cc = load_classes()
    raw_root = Path(args.raw_root).resolve()
    out = Path(args.out)
    only = {s for s in args.sources.split(",") if s}
    if args.inputs:
        files = [Path(p) for p in args.inputs]
    else:
        everything = sorted(Path(args.coco_dir).glob("*.json"))
        bases = [f for f in everything if not f.name.endswith(".pseudo.json")]
        if only:
            bases = [f for f in bases if f.stem in only]
        if args.no_pseudo:
            files = bases
        elif args.pseudo_dir:
            pd = Path(args.pseudo_dir)
            files = [pd / f"{f.stem}.pseudo.json" if (pd / f"{f.stem}.pseudo.json").exists() else f for f in bases]
        else:  # base then its pseudo copy (name order), the later file wins
            files = sorted(bases + [f for f in everything if f.name.endswith(".pseudo.json")
                                    and (not only or f.name[: -len(".pseudo.json")] in only)])
    exclude = {s for s in args.exclude_sources.split(",") if s}
    keep_ids = {cc.name_to_id[n] for n in args.keep_classes.split(",") if n}
    src_ids = parse_source_classes(args.source_classes, cc.name_to_id)
    person_id = cc.name_to_id["person"]
    drop_files: set[str] = set()
    for dl in args.drop_list:
        drop_files.update(json.loads(Path(dl).read_text()))
    if drop_files:
        print(f"drop list: {len(drop_files)} flagged images left out")
    ratios = tuple(float(x) for x in args.ratios.split(","))
    assert len(ratios) == 3 and abs(sum(ratios) - 1) < 1e-6, "--ratios must be 3 numbers summing to 1"

    # 1. load. The same image file may appear in several json files (for
    # example <source>.json and <source>.pseudo.json): the file loaded LAST
    # wins, image record and boxes together. Files load in name order, so
    # "x.pseudo.json" overrides "x.json".
    by_file: dict[str, tuple[dict, list[dict]]] = {}
    for f in files:
        d = load_coco(f)
        local: dict[int, dict] = {}
        for img in d["images"]:
            if img.get("source_id") in exclude or (only and img.get("source_id") not in only):
                continue
            if args.commercial_only and img.get("commercial_use_ok") != "yes":
                continue
            if min(img["width"], img["height"]) < args.min_side:
                continue
            if img.get("review_status") == "rejected" or img["file_name"] in drop_files:
                continue
            if img.get("source_id") in src_ids:
                lab = effective_labelled(img, src_ids)
                if not lab:
                    continue
                img = dict(img, labelled_categories=sorted(lab))
            if keep_ids:
                lab = keep_ids & set(img.get("labelled_categories", []))
                if not lab:
                    continue  # labels none of the POC classes: its unlabelled helmets would teach "background"
                img = dict(img, labelled_categories=sorted(lab))
            local[img["id"]] = img
        local_anns: dict[int, list[dict]] = defaultdict(list)
        for a in d["annotations"]:
            if a["image_id"] not in local:
                continue
            if a.get("pseudo") and a.get("score", 1.0) < args.min_pseudo_score:
                continue
            if args.no_person and a["category_id"] == cc.name_to_id["person"]:
                continue
            if keep_ids and a["category_id"] not in keep_ids:
                continue
            im_ = local[a["image_id"]]
            if keep_ids or im_.get("source_id") in src_ids:
                # only boxes of classes this image labels (POC / probation limits): a human box needs its class
                # in the (limited) human label set, a pseudo / ignore box in the pseudo-labelled set
                allowed = im_.get("pseudo_labelled_categories", []) if a.get("pseudo") \
                    else im_.get("labelled_categories", [])
                if a["category_id"] not in set(allowed):
                    continue
            local_anns[a["image_id"]].append(a)
        for iid, img in local.items():
            by_file[img["file_name"]] = (img, local_anns[iid])
        print(f"loaded {f.name}: {len(local)} images")
    images = [img for img, _ in by_file.values()]
    anns_by_file: dict[str, list[dict]] = {k: v for k, (_, v) in by_file.items()}

    # 2-3. near-duplicates
    hashes = load_hashes(images, raw_root, Path("data/cache/phash.json"))
    images = [i for i in images if i["file_name"] in hashes]
    by_name = {i["file_name"]: i for i in images}
    site_of_file = {i["file_name"]: i["site_id"] for i in images}
    dropped = set()
    for cluster in near_duplicate_clusters(hashes, args.dup_dist):
        order = sorted(cluster, key=lambda k: keep_priority(by_name[k], len(human_boxes(anns_by_file[k]))),
                       reverse=True)
        dropped.update(thin_cluster(order, hashes, args.dup_dist))
    kept_images = [i for i in images if i["file_name"] not in dropped]
    print(f"near-duplicates removed: {len(dropped)}; images left: {len(kept_images)}")

    # 4. split: fixed map first, new sites assigned class-aware, then near-copy links (R6)
    map_path = Path(args.split_map) if args.split_map else None
    fixed = load_split_map(map_path)
    new_imgs = [i for i in kept_images if i["site_id"] not in fixed]
    split_of_site = {s_: v for s_, v in fixed.items()}
    if new_imgs:
        split_of_site.update(assign_splits(new_imgs, ratios,
                                           {s_ for s_ in args.test_sources.split(",") if s_},
                                           {s_ for s_ in args.val_sources.split(",") if s_},
                                           anns_by_file))
    link_stats = {"link_groups": 0, "sites_moved": 0, "groups_unresolved": 0}
    if args.link_dist > args.dup_dist:
        # on ALL loaded images (dropped copies too), so every copy of a photo shares one split
        groups = site_link_groups(near_duplicate_clusters(hashes, args.link_dist), site_of_file)
        link_stats = resolve_links(split_of_site, groups, set(fixed))
        print(f"cross-source links (pHash <= {args.link_dist}): {link_stats}")
    for i in images:  # sites seen only through dropped duplicates (only possible with links off)
        split_of_site.setdefault(i["site_id"], "train")
    if map_path is not None:
        added = {s_: split_of_site[s_] for s_ in {i["site_id"] for i in images}}
        save_split_map(map_path, {**added, **fixed}, f"{out} ({len(added) - len(set(added) & set(fixed))} new sites)")
        print(f"split map: {len(fixed)} fixed sites reused, {len(set(added) - set(fixed))} added -> {map_path}")
    images = cap_train_images(kept_images, split_of_site, parse_caps(args.max_train))

    rare_ids = {cc.name_to_id[n] for n in args.repeat_classes.split(",") if n}
    rep: dict[str, int] = {}
    if rare_ids:
        train_classes = {i["file_name"]: {a["category_id"] for a in anns_by_file[i["file_name"]] if not a.get("iscrowd")}
                         for i in images if split_of_site[i["site_id"]] == "train"}
        rep = repeat_factors(train_classes, rare_ids, args.repeat_target, args.repeat_cap)

    # 5. write
    report: dict[str, Any] = {s: {"images": 0, "boxes": Counter(), "sources": Counter()} for s in SPLITS}
    datasets = {s: {"info": {"description": "eAACS PPE merged", "split": s}, "licenses": [],
                    "categories": [c for c in cc.coco_categories()
                                   if not (args.no_person and c["name"] == "person")],
                    "images": [], "annotations": []} for s in SPLITS}
    next_ann = 1
    for new_id, img in enumerate(sorted(images, key=lambda i: i["file_name"]), start=1):
        split = split_of_site[img["site_id"]]
        d = datasets[split]
        split_dir = out / split
        split_dir.mkdir(parents=True, exist_ok=True)
        name = flat_name(img["file_name"])
        src = raw_root / img["file_name"]
        dst = split_dir / name
        anns = anns_by_file[img["file_name"]]
        ignore_boxes = boxes_to_blank(anns, person_id) if (args.blank_ignore and split == "train") else []
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if ignore_boxes:
            blank_regions(src, dst, ignore_boxes)
            report[split]["blanked_images"] = report[split].get("blanked_images", 0) + 1
        else:
            os.symlink(src, dst)
        new_img = dict(img, id=new_id, file_name=name, orig_file_name=img["file_name"], split=split)
        d["images"].append(new_img)
        for a in anns:
            d["annotations"].append(dict(a, id=next_ann, image_id=new_id))
            next_ann += 1
            if not a.get("iscrowd"):
                report[split]["boxes"][cc.id_to_name[a["category_id"]]] += 1
        report[split]["images"] += 1
        report[split]["sources"][img["source_id"]] += 1
        for r in range(1, rep.get(img["file_name"], 1)):  # O3: extra train copies of rare-class images
            rname = f"rep{r}__{name}"
            link = split_dir / rname
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(name, link)
            extra_id = 10_000_000 * r + new_id
            d["images"].append(dict(new_img, id=extra_id, file_name=rname, repeat_of=name))
            for a in anns:
                d["annotations"].append(dict(a, id=next_ann, image_id=extra_id))
                next_ann += 1
            report[split]["repeated_copies"] = report[split].get("repeated_copies", 0) + 1
    report["links"] = link_stats
    for s in SPLITS:
        save_coco(datasets[s], out / s / "_annotations.coco.json")
    (out / "split_report.json").write_text(json.dumps(report, indent=2, default=dict))
    for s in SPLITS:
        print(f"{s}: {report[s]['images']} images (+{report[s].get('repeated_copies', 0)} repeats); "
              f"boxes {dict(report[s]['boxes'])}")
    print(f"wrote {out}/{{train,valid,test}}/_annotations.coco.json")


if __name__ == "__main__":
    main()
