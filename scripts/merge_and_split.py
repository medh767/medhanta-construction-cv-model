#!/usr/bin/env python3
"""Merge converted sources, remove near-duplicate images, split by site/source.

Input : data/coco/<source_id>.json (from convert_to_coco.py and pseudo_label.py)
Output: <out>/{train,valid,test}/_annotations.coco.json + images (symlinks)
        This is the folder layout RF-DETR expects; D-FINE reads the same json
        files (see train/train_dfine.md).

Steps
 1. load sources (optionally only commercial_use_ok == yes: the product build)
 2. perceptual hash (pHash, 64 bit) per image, cached in data/cache/phash.json
 3. near-duplicate clusters: Hamming distance <= --dup-dist (default 4),
    found with multi-index hashing (no O(n^2) loop). One image per cluster is
    kept: own_site > commercial OK > more labelled categories > more boxes
 4. split by GROUP (site_id), never by image: frames of one site / video stay
    together. Groups are assigned per source, class-aware (rare classes are
    spread over train/valid/test), so every source and class shows up in val
    and test. --drop-list leaves out images noise_check.py flagged. --test-sources / --val-sources hold out whole sources
    (best test of "new site" generalisation).
 5. write the split folders and split_report.json (boxes per class and split)

Usage:
  python scripts/merge_and_split.py --out data/merged
  python scripts/merge_and_split.py --out data/merged_product --commercial-only
  python scripts/merge_and_split.py --out data/merged --test-sources own_site_03,own_site_07
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.coco import load_coco, save_coco  # noqa: E402
from eaacs_ppe.config import load_classes  # noqa: E402

SPLITS = ("train", "valid", "test")


# ---- perceptual hash -------------------------------------------------------------

def phash_int(path: Path) -> int:
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        h = imagehash.phash(im.convert("L"), hash_size=8)
    return int(str(h), 16)


def load_hashes(images: list[dict], raw_root: Path, cache_path: Path,
                hash_fn: Callable[[Path], int] = phash_int) -> dict[str, int]:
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
    for members in buckets.values():
        if len(members) < 2:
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


def keep_priority(img: dict, n_boxes: int) -> tuple:
    return (
        img.get("source") == "own_site",
        img.get("commercial_use_ok") == "yes",
        len(img.get("labelled_categories", [])),
        n_boxes,
        img["file_name"],  # stable tie-break
    )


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
            for a in anns_by_file.get(img["file_name"], []):
                if not a.get("iscrowd"):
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
    args = ap.parse_args()

    cc = load_classes()
    raw_root = Path(args.raw_root).resolve()
    out = Path(args.out)
    files = [Path(p) for p in args.inputs] if args.inputs else sorted(Path(args.coco_dir).glob("*.json"))
    exclude = {s for s in args.exclude_sources.split(",") if s}
    keep_ids = {cc.name_to_id[n] for n in args.keep_classes.split(",") if n}
    src_ids: dict[str, set[int]] = {}
    for part in [x for x in args.source_classes.split(";") if x.strip()]:
        sid, names = part.split(":", 1)
        src_ids[sid.strip()] = {cc.name_to_id[n] for n in names.split("+") if n}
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
            if img.get("source_id") in exclude:
                continue
            if args.commercial_only and img.get("commercial_use_ok") != "yes":
                continue
            if min(img["width"], img["height"]) < args.min_side:
                continue
            if img.get("review_status") == "rejected" or img["file_name"] in drop_files:
                continue
            limit = src_ids.get(img.get("source_id"))
            if limit is not None:
                lab = limit & set(img.get("labelled_categories", []))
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
            if (keep_ids or im_.get("source_id") in src_ids) and a["category_id"] not in (
                    set(im_.get("labelled_categories", [])) | set(im_.get("pseudo_labelled_categories", []))):
                continue  # only boxes of classes this image labels (POC / probation limits)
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
    dropped = set()
    for cluster in near_duplicate_clusters(hashes, args.dup_dist):
        best = max(cluster, key=lambda k: keep_priority(by_name[k], len(anns_by_file[k])))
        dropped.update(k for k in cluster if k != best)
    images = [i for i in images if i["file_name"] not in dropped]
    print(f"near-duplicates removed: {len(dropped)}; images left: {len(images)}")

    # 4. split
    split_of_site = assign_splits(images, ratios,
                                  {s for s in args.test_sources.split(",") if s},
                                  {s for s in args.val_sources.split(",") if s},
                                  anns_by_file)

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
        ignore_boxes = [a["bbox"] for a in anns if a.get("iscrowd")]
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if args.blank_ignore and ignore_boxes:
            blank_regions(src, dst, ignore_boxes)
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
    for s in SPLITS:
        save_coco(datasets[s], out / s / "_annotations.coco.json")
    (out / "split_report.json").write_text(json.dumps(report, indent=2, default=dict))
    for s in SPLITS:
        print(f"{s}: {report[s]['images']} images; boxes {dict(report[s]['boxes'])}")
    print(f"wrote {out}/{{train,valid,test}}/_annotations.coco.json")


if __name__ == "__main__":
    main()
