"""Review changes in merge_and_split.py: fixed split map (R6), cross-source links (R6),
human-only stratification (R6), blank-ignore person rule (R1), full-size copy wins (R4),
rare-class repeats (O3). No network, no GPU, no numpy needed."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load_script(name, folder="scripts"):
    spec = importlib.util.spec_from_file_location(f"_{name}", REPO / folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


merge = load_script("merge_and_split")

PERSON, HELMET, VEST, SHOES, BAD_SHOES, GLOVES = 11, 1, 5, 3, 4, 10


def _img(iid, fn, source, site, labelled=(1,), w=640, h=480):
    return {"id": iid, "file_name": fn, "width": w, "height": h, "source": "other_public", "source_id": source,
            "site_id": site, "commercial_use_ok": "yes", "labelled_categories": list(labelled),
            "pseudo_labelled_categories": [], "status_hints": []}


def _ann(aid, iid, cid, bbox=(10, 10, 20, 20), **kw):
    return {"id": aid, "image_id": iid, "category_id": cid, "bbox": list(bbox), "area": 400, "iscrowd": 0,
            "attributes": {}, **kw}


class TestBlankRule(unittest.TestCase):
    def test_person_and_touching_ignore_boxes_are_not_blanked(self):
        anns = [
            _ann(1, 1, HELMET, (100, 100, 30, 30)),                       # human helmet
            _ann(2, 1, PERSON, (80, 90, 80, 300), iscrowd=1, pseudo=True),  # unsure person: never blanked
            _ann(3, 1, VEST, (110, 120, 40, 40), iscrowd=1, pseudo=True),  # touches the helmet: kept
            _ann(4, 1, VEST, (400, 300, 40, 50), iscrowd=1, pseudo=True),  # free-standing: blanked
        ]
        self.assertEqual(merge.boxes_to_blank(anns, PERSON), [[400, 300, 40, 50]])

    def test_kept_person_box_does_not_protect_ignore_boxes(self):
        # re-check B2: an unsure shoe inside a labelled (or pseudo) worker box must still be blanked
        anns = [
            _ann(1, 1, PERSON, (80, 90, 80, 300)),                              # kept person box
            _ann(2, 1, PERSON, (300, 90, 80, 300), pseudo=True, score=0.9),     # kept pseudo person
            _ann(3, 1, BAD_SHOES, (85, 360, 20, 25), iscrowd=1, pseudo=True),   # inside person 1: blanked
            _ann(4, 1, GLOVES, (320, 250, 20, 20), iscrowd=1, pseudo=True),     # inside person 2: blanked
            _ann(5, 1, SHOES, (120, 365, 30, 25)),                              # human shoe
            _ann(6, 1, SHOES, (125, 370, 20, 20), iscrowd=1, pseudo=True),      # touches the human shoe: kept
        ]
        self.assertEqual(merge.boxes_to_blank(anns, PERSON), [[85, 360, 20, 25], [320, 250, 20, 20]])

    def test_nothing_to_blank_without_ignore_boxes(self):
        self.assertEqual(merge.boxes_to_blank([_ann(1, 1, HELMET)], PERSON), [])


class TestKeepPriority(unittest.TestCase):
    def test_full_size_copy_wins_over_resized_copy(self):
        big = _img(1, "a/big.jpg", "a", "a:1", w=1920, h=1080)
        small = _img(2, "b/small.jpg", "b", "b:1", w=640, h=640)
        best = max([small, big], key=lambda i: merge.keep_priority(i, 3 if i is small else 1))
        self.assertIs(best, big)


class TestRepeat(unittest.TestCase):
    def test_rare_class_repeated_up_to_cap(self):
        classes = {f"h{i}": {HELMET} for i in range(95)}
        classes.update({f"f{i}": {HELMET, BAD_SHOES} for i in range(4)})    # 4% -> needs 3x for 12%
        classes.update({"g0": {GLOVES}})                                     # 1% -> capped at 4x
        fac = merge.repeat_factors(classes, {BAD_SHOES, GLOVES}, target=0.12, cap=4)
        self.assertEqual(fac["h0"], 1)
        self.assertEqual(fac["f0"], 3)
        self.assertEqual(fac["g0"], 4)

    def test_common_class_not_repeated(self):
        fac = merge.repeat_factors({"a": {GLOVES}, "b": {GLOVES}, "c": set()}, {GLOVES})
        self.assertEqual(set(fac.values()), {1})


class TestLinks(unittest.TestCase):
    def test_group_spanning_test_moves_to_test(self):
        split = {"a:1": "train", "b:1": "test", "c:1": "valid"}
        st = merge.resolve_links(split, [{"a:1", "b:1", "c:1"}], fixed=set())
        self.assertEqual(set(split.values()), {"test"})
        self.assertEqual(st["sites_moved"], 2)

    def test_train_valid_group_moves_to_valid(self):
        split = {"a:1": "train", "b:1": "valid"}
        merge.resolve_links(split, [{"a:1", "b:1"}], fixed=set())
        self.assertEqual(split, {"a:1": "valid", "b:1": "valid"})

    def test_fixed_sites_never_move_new_ones_follow(self):
        split = {"a:1": "train", "new:1": "test"}
        merge.resolve_links(split, [{"a:1", "new:1"}], fixed={"a:1"})
        self.assertEqual(split, {"a:1": "train", "new:1": "train"})

    def test_site_groups_are_transitive(self):
        groups = merge.site_link_groups([["f1", "f2"], ["f2", "f3"], ["f4"]],
                                        {"f1": "a:1", "f2": "b:1", "f3": "c:1", "f4": "d:1"})
        self.assertEqual(groups, [{"a:1", "b:1", "c:1"}])


class TestHumanOnlyStratify(unittest.TestCase):
    def test_pseudo_boxes_do_not_change_split(self):
        imgs, human, mixed = [], {}, {}
        for g in range(120):
            fn = f"{g}.jpg"
            imgs.append({"source_id": "s", "site_id": f"s:{g}", "file_name": fn})
            human[fn] = [{"category_id": HELMET}] + ([{"category_id": BAD_SHOES}] if g % 10 == 0 else [])
            mixed[fn] = human[fn] + [{"category_id": VEST, "pseudo": True}] * (g % 7) + \
                [{"category_id": GLOVES, "pseudo": True, "iscrowd": 1}]
        a = merge.assign_splits(imgs, (0.8, 0.1, 0.1), set(), set(), human)
        b = merge.assign_splits(imgs, (0.8, 0.1, 0.1), set(), set(), mixed)
        self.assertEqual(a, b)


class TestSplitMapReuse(unittest.TestCase):
    """End to end through main(): the second merge (with pseudo boxes and a new source) keeps every split."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.old_cwd = os.getcwd()
        os.chdir(self.td.name)
        self.hashes = {}
        self.orig_phash = merge.phash_int
        merge.phash_int = lambda p: self.hashes[Path(p).relative_to(Path("data/raw").resolve()).as_posix()]

    def tearDown(self):
        merge.phash_int = self.orig_phash
        os.chdir(self.old_cwd)
        self.td.cleanup()

    def _source(self, sid, n, base_hash, labelled=(HELMET,)):
        d = {"images": [], "annotations": [], "categories": [{"id": c, "name": str(c)} for c in range(1, 13)]}
        for i in range(n):
            fn = f"{sid}/{sid}_{i}.jpg"
            Path("data/raw", fn).parent.mkdir(parents=True, exist_ok=True)
            Path("data/raw", fn).write_bytes(b"x")
            self.hashes[fn] = (base_hash * 7919 + i * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            d["images"].append(_img(i + 1, fn, sid, f"{sid}:{i // 2}", labelled))
            d["annotations"].append(_ann(i + 1, i + 1, labelled[0]))
            if i % 9 == 0:
                d["annotations"].append(_ann(1000 + i, i + 1, labelled[-1], (200, 200, 30, 30)))
        Path("data/coco").mkdir(parents=True, exist_ok=True)
        Path(f"data/coco/{sid}.json").write_text(json.dumps(d))
        return d

    def _run(self, *argv):
        old = sys.argv
        sys.argv = ["merge_and_split.py", "--coco-dir", "data/coco", "--raw-root", "data/raw", "--min-side", "1",
                    "--split-map", "data/split_map.json", *argv]
        try:
            merge.main()
        finally:
            sys.argv = old

    def _splits(self, out):
        res = {}
        for sp in ("train", "valid", "test"):
            d = json.loads(Path(out, sp, "_annotations.coco.json").read_text())
            res.update({i["orig_file_name"]: sp for i in d["images"] if "repeat_of" not in i})
        return res

    def test_second_merge_reuses_every_split(self):
        self._source("s1", 80, 1, (HELMET, BAD_SHOES))
        self._source("s2", 40, 2, (SHOES, BAD_SHOES))
        # a near copy of s1_3 inside s2 (6 bits differ): must land in the same split as s1_3
        self.hashes["s2/s2_5.jpg"] = self.hashes["s1/s1_3.jpg"] ^ 0b111111
        self._run("--out", "data/m1", "--no-pseudo")
        first = self._splits("data/m1")
        self.assertEqual(first["s1/s1_3.jpg"], first["s2/s2_5.jpg"])
        smap = json.loads(Path("data/split_map.json").read_text())["sites"]
        # round 2: pseudo vests on many s1 images (would shift a class-aware split) + a new source
        d = json.loads(Path("data/coco/s1.json").read_text())
        for k, img in enumerate(d["images"]):
            img["pseudo_labelled_categories"] = [VEST]
            d["annotations"] += [_ann(5000 + k * 10 + j, img["id"], VEST, (300 + j, 50, 20, 40), pseudo=True)
                                 for j in range(k % 5)]
        Path("data/coco_pl").mkdir()
        Path("data/coco_pl/s1.pseudo.json").write_text(json.dumps(d))
        self._source("s3", 30, 3, (GLOVES,))
        self._run("--out", "data/m2", "--pseudo-dir", "data/coco_pl", "--repeat-classes", "improper_footwear")
        second = self._splits("data/m2")
        for fn, sp in first.items():
            self.assertEqual(second[fn], sp, fn)
        smap2 = json.loads(Path("data/split_map.json").read_text())["sites"]
        self.assertTrue(set(smap) < set(smap2))
        self.assertTrue(all(smap2[k] == v for k, v in smap.items()))
        self.assertTrue(any(k.startswith("s3:") for k in smap2))
        # pseudo boxes were loaded in round 2, repeats only in train
        tr = json.loads(Path("data/m2/train/_annotations.coco.json").read_text())
        self.assertTrue(any(a.get("pseudo") for a in tr["annotations"]))
        self.assertTrue(any("repeat_of" in i for i in tr["images"]))
        for sp in ("valid", "test"):
            d = json.loads(Path("data/m2", sp, "_annotations.coco.json").read_text())
            self.assertFalse(any("repeat_of" in i for i in d["images"]))


if __name__ == "__main__":
    unittest.main()
