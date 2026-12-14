"""Converter, dedupe and split logic on tiny generated data (no network, no GPU)."""

import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


convert = load_script("convert_to_coco")
merge = load_script("merge_and_split")


class TestSiteKey(unittest.TestCase):
    def test_roboflow_suffix_and_frame_numbers(self):
        a = convert.site_key("rf", "train/site7_cam2_000123_jpg.rf.ab12cd.jpg")
        b = convert.site_key("rf", "valid/site7_cam2_000999_jpg.rf.ffeedd.jpg")
        self.assertEqual(a, b)
        self.assertEqual(a, "rf:site7_cam2")

    def test_custom_regex(self):
        self.assertEqual(convert.site_key("own", "s03/cam1/x.jpg", r"^(s\d+)/"), "own:s03")


class TestConvert(unittest.TestCase):
    def _source(self, fmt, labels, class_map=None):
        return {"id": "tsrc", "name": "t", "licence": "CC BY 4.0", "licence_short": "CC-BY-4.0",
                "commercial_use_ok": True, "use": "product", "source_group": "other_public",
                "labels": labels, "class_map": class_map or {}, "format": fmt,
                "download": {"method": "manual"}, "needs_account": False}

    def test_yolo(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            base = raw / "tsrc"
            (base / "train" / "images").mkdir(parents=True)
            (base / "train" / "labels").mkdir(parents=True)
            Image.new("RGB", (640, 480)).save(base / "train" / "images" / "a.jpg")
            (base / "train" / "labels" / "a.txt").write_text(
                "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.2\n2 0.7 0.7 0.2 0.4\n3 0.1 0.1 0.05 0.05\n")
            (base / "data.yaml").write_text("names: ['Hardhat', 'NO-Safety Vest', 'boots', 'Safety Cone']\n")
            src = self._source("yolo", ["helmet", "safety_shoes"], {"boots": "safety_shoes"})
            out = convert.Converter(src, raw).run(Path(td) / "coco")
            d = json.loads(out.read_text())
            self.assertEqual(len(d["images"]), 1)
            img = d["images"][0]
            self.assertEqual(img["file_name"], "tsrc/train/images/a.jpg")
            self.assertEqual(img["commercial_use_ok"], "yes")
            self.assertEqual(img["labelled_categories"], [1, 3])
            self.assertEqual(img["orig_split"], "train")
            self.assertEqual(len(img["status_hints"]), 1)
            self.assertEqual(img["status_hints"][0]["item"], "vest")
            cats = sorted(a["category_id"] for a in d["annotations"])
            self.assertEqual(cats, [1, 3])  # cone dropped, hint not a box
            helmet = next(a for a in d["annotations"] if a["category_id"] == 1)
            self.assertEqual(helmet["bbox"], [288.0, 216.0, 64.0, 48.0])

    def test_class_report_unknown_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            base = raw / "tsrc"
            (base / "train" / "images").mkdir(parents=True)
            (base / "train" / "labels").mkdir(parents=True)
            Image.new("RGB", (640, 480)).save(base / "train" / "images" / "a.jpg")
            (base / "train" / "labels" / "a.txt").write_text(
                "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.2\n2 0.7 0.7 0.2 0.4\n")
            (base / "data.yaml").write_text("names: ['helmet', 'Safety Cone', 'mystery']\n")
            src = self._source("yolo", ["helmet"])
            convert.Converter(src, raw).run(Path(td) / "coco")
            rep = json.loads((Path(td) / "coco_reports" / "tsrc.json").read_text())
            self.assertEqual(rep["unknown"], {"mystery": 1})  # explicit drop (cone) is a decision, not unknown
            self.assertEqual(rep["dropped"], {"Safety Cone": 1, "mystery": 1})
            self.assertEqual(rep["mapped"]["helmet"], {"boxes": 1, "target": "helmet"})
            dropped = json.loads((Path(td) / "coco_reports" / "tsrc.dropped.json").read_text())
            self.assertEqual(sorted(d[1] for d in dropped), ["Safety Cone", "mystery"])
            # an audit decision (override file) maps it and the source has no unknown class left
            out = convert.Converter(src, raw, {"mystery": "safety_shoes", "helmet": "drop"}).run(Path(td) / "coco")
            d = json.loads(out.read_text())
            self.assertEqual([a["category_id"] for a in d["annotations"]], [3])
            rep = json.loads((Path(td) / "coco_reports" / "tsrc.json").read_text())
            self.assertEqual(rep["unknown"], {})

    def test_voc(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            base = raw / "tsrc"
            (base / "Annotations").mkdir(parents=True)
            (base / "JPEGImages").mkdir(parents=True)
            Image.new("RGB", (400, 400)).save(base / "JPEGImages" / "x.png")
            (base / "Annotations" / "x.xml").write_text(
                "<annotation><filename>x.png</filename><size><width>400</width><height>400</height></size>"
                "<object><name>head</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50</xmax><ymax>60</ymax>"
                "</bndbox></object></annotation>")
            out = convert.Converter(self._source("voc", ["helmet", "no_helmet"]), raw).run(Path(td) / "coco")
            d = json.loads(out.read_text())
            self.assertEqual(d["annotations"][0]["category_id"], 2)  # head -> no_helmet
            self.assertEqual(d["annotations"][0]["bbox"], [10.0, 20.0, 40.0, 40.0])


class TestDedupe(unittest.TestCase):
    def test_near_duplicates_found_without_full_scan(self):
        rnd = random.Random(0)
        hashes = {f"img{i}": rnd.getrandbits(64) for i in range(2000)}
        base = hashes["img0"]
        hashes["dup_a"] = base ^ 0b1011  # 3 bits differ
        hashes["dup_b"] = base ^ (1 << 63) ^ (1 << 40) ^ (1 << 20) ^ 1  # 4 bits
        hashes["far"] = base ^ 0x1F1F  # 10 bits
        clusters = merge.near_duplicate_clusters(hashes, max_dist=4)
        big = [c for c in clusters if "img0" in c]
        self.assertEqual(len(big), 1)
        self.assertEqual(set(big[0]), {"img0", "dup_a", "dup_b"})
        self.assertFalse(any("far" in c for c in clusters))

    def test_keep_priority_prefers_own_then_commercial(self):
        own = {"source": "own_site", "commercial_use_ok": "yes", "file_name": "b"}
        pub = {"source": "other_public", "commercial_use_ok": "yes", "labelled_categories": [1, 2, 3],
               "file_name": "a"}
        nc = {"source": "sh17", "commercial_use_ok": "no", "labelled_categories": list(range(1, 12)),
              "file_name": "c"}
        best = max([own, pub, nc], key=lambda i: merge.keep_priority(i, 5))
        self.assertIs(best, own)
        self.assertIs(max([pub, nc], key=lambda i: merge.keep_priority(i, 5)), pub)


class TestSplit(unittest.TestCase):
    def test_groups_never_cross_splits_and_ratios_close(self):
        imgs = []
        for g in range(200):
            for k in range(1 + g % 7):
                imgs.append({"source_id": "s1", "site_id": f"s1:g{g}", "file_name": f"{g}_{k}"})
        for g in range(5):
            imgs.append({"source_id": "own_site", "site_id": f"own:{g}", "file_name": f"o{g}"})
        split = merge.assign_splits(imgs, (0.8, 0.1, 0.1), test_sources=set(), val_sources=set())
        counts = {"train": 0, "valid": 0, "test": 0}
        for i in imgs:
            if i["source_id"] == "s1":
                counts[split[i["site_id"]]] += 1
        n = sum(counts.values())
        self.assertAlmostEqual(counts["train"] / n, 0.8, delta=0.03)
        self.assertAlmostEqual(counts["test"] / n, 0.1, delta=0.03)
        own_splits = {split[f"own:{g}"] for g in range(5)}
        self.assertTrue({"valid", "test"} & own_splits)  # small sources still reach val/test

    def test_hold_out_source(self):
        imgs = [{"source_id": "own_site", "site_id": "own:a", "file_name": "1"},
                {"source_id": "x", "site_id": "x:a", "file_name": "2"}]
        split = merge.assign_splits(imgs, (0.8, 0.1, 0.1), test_sources={"own_site"}, val_sources=set())
        self.assertEqual(split["own:a"], "test")

    def test_rare_class_reaches_every_split(self):
        # 300 groups; only 12 hold the rare class 7, all of them small
        imgs, anns = [], {}
        for g in range(300):
            for k in range(3):
                fn = f"{g}_{k}"
                imgs.append({"source_id": "s1", "site_id": f"s1:g{g}", "file_name": fn})
                anns[fn] = [{"category_id": 1}] + ([{"category_id": 7}] if g % 25 == 0 else [])
        split = merge.assign_splits(imgs, (0.8, 0.1, 0.1), set(), set(), anns)
        rare = {split[f"s1:g{g}"] for g in range(0, 300, 25)}
        self.assertEqual(rare, {"train", "valid", "test"})
        n_train = sum(1 for i in imgs if split[i["site_id"]] == "train")
        self.assertAlmostEqual(n_train / len(imgs), 0.8, delta=0.03)


noise = load_script("noise_check")


class TestNoiseCheck(unittest.TestCase):
    def test_clean_image_not_flagged(self):
        labels = [(5, [0, 0, 10, 10]), (5, [20, 20, 30, 30])]
        preds = [(5, [0, 0, 10, 11], 0.9), (5, [20, 21, 30, 30], 0.8)]
        r = noise.judge_image(labels, preds, 0.3, 0.6)
        self.assertEqual((r["confirmed"], r["unconfirmed"], r["missing"]), (2, 0, 0))
        self.assertFalse(noise.is_flagged(r, 2))

    def test_missing_labels_flagged(self):
        labels = [(5, [0, 0, 10, 10])]
        preds = [(5, [0, 0, 10, 10], 0.9), (5, [50, 50, 60, 60], 0.95), (5, [80, 80, 90, 90], 0.7)]
        r = noise.judge_image(labels, preds, 0.3, 0.6)
        self.assertEqual(r["missing"], 2)
        self.assertTrue(noise.is_flagged(r, 2))

    def test_wrong_labels_flagged(self):
        labels = [(5, [0, 0, 10, 10]), (5, [40, 40, 50, 50]), (5, [70, 70, 80, 80])]
        preds = [(5, [0, 0, 10, 10], 0.9), (6, [40, 40, 50, 50], 0.9)]  # other class at box 2
        r = noise.judge_image(labels, preds, 0.3, 0.6)
        self.assertEqual(r["unconfirmed"], 2)
        self.assertTrue(noise.is_flagged(r, 2))

    def test_low_score_does_not_confirm(self):
        r = noise.judge_image([(5, [0, 0, 10, 10])], [(5, [0, 0, 10, 10], 0.1)], 0.3, 0.6)
        self.assertEqual(r["confirmed"], 0)


if __name__ == "__main__":
    unittest.main()
