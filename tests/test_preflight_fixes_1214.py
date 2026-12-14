"""Fixes after the first preflight on the GPU box (14 Dec 2026)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import merge_and_split as m  # noqa: E402
from eaacs_ppe.config import parse_mapping_value  # noqa: E402


class TestThinCluster(unittest.TestCase):
    def test_video_chain_keeps_distinct_frames(self):
        # frames 0..9, each 3 bits from the previous one: one transitive cluster at distance 4
        hashes, h = {}, 0
        for i in range(10):
            hashes[f"f{i}"] = h
            h ^= (0b111 << (3 * i))
        drop = m.thin_cluster([f"f{i}" for i in range(10)], hashes, 4)
        self.assertLess(len(drop), 9)          # not collapsed to one image
        self.assertNotIn("f0", drop)           # highest priority always kept

    def test_exact_copies_collapse(self):
        hashes = {"a": 5, "b": 5, "c": 5}
        self.assertEqual(m.thin_cluster(["a", "b", "c"], hashes, 4), {"b", "c"})


class TestResolveLinksMajority(unittest.TestCase):
    def test_majority_wins_not_test(self):
        split = {"s1": "train", "s2": "train", "s3": "test"}
        stats = m.resolve_links(split, [{"s1", "s2", "s3"}], set())
        self.assertEqual(set(split.values()), {"train"})
        self.assertEqual(stats["sites_moved"], 1)

    def test_tie_goes_to_test(self):
        split = {"s1": "train", "s2": "test"}
        m.resolve_links(split, [{"s1", "s2"}], set())
        self.assertEqual(set(split.values()), {"test"})

    def test_fixed_sites_never_move(self):
        split = {"s1": "test", "s2": "train", "s3": "train"}
        m.resolve_links(split, [{"s1", "s2", "s3"}], {"s1"})
        self.assertEqual(split["s1"], "test")


class TestIgnoreMapping(unittest.TestCase):
    def test_ignore_category(self):
        r = parse_mapping_value("ignore:improper_footwear", {"improper_footwear": 4})
        self.assertEqual((r.kind, r.category), ("ignore", "improper_footwear"))

    def test_ignore_unknown_category(self):
        with self.assertRaises(ValueError):
            parse_mapping_value("ignore:nonsense", {"improper_footwear": 4})


if __name__ == "__main__":
    unittest.main()


class TestTrainCap(unittest.TestCase):
    def test_cap_only_train_of_named_source(self):
        imgs = [{"file_name": f"a{i}.jpg", "source_id": "A", "site_id": f"sa{i}"} for i in range(10)]
        imgs += [{"file_name": "a_val.jpg", "source_id": "A", "site_id": "sv"},
                 {"file_name": "b0.jpg", "source_id": "B", "site_id": "sb"}]
        split = {f"sa{i}": "train" for i in range(10)} | {"sv": "valid", "sb": "train"}
        out = m.cap_train_images(imgs, split, m.parse_caps("A:4"))
        names = {i["file_name"] for i in out}
        self.assertEqual(len([n for n in names if n.startswith("a") and n != "a_val.jpg"]), 4)
        self.assertIn("a_val.jpg", names)
        self.assertIn("b0.jpg", names)
        self.assertEqual(out, m.cap_train_images(imgs, split, m.parse_caps("A:4")))  # deterministic

    def test_no_caps(self):
        imgs = [{"file_name": "x", "source_id": "A", "site_id": "s"}]
        self.assertEqual(m.cap_train_images(imgs, {"s": "train"}, {}), imgs)
