"""Preflight hard failures (R5), licence reading (O8) and the helmet-box decision (R4)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pre = load_script("preflight")
audit = load_script("audit_labels")
lic = load_script("check_licences")


class TestPreflightSources(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        for d in ("coco", "reports", "raw"):
            (self.root / d).mkdir()

    def tearDown(self):
        self.td.cleanup()

    def _src(self, sid, commercial="yes", unknown=None, report=True):
        img = {"id": 1, "file_name": f"{sid}/a.jpg", "commercial_use_ok": commercial, "source_id": sid,
               "labelled_categories": [4]}
        (self.root / "coco" / f"{sid}.json").write_text(json.dumps({"images": [img], "annotations": []}))
        if report:
            (self.root / "reports" / f"{sid}.json").write_text(json.dumps({"mapped": {}, "unknown": unknown or {}}))

    def _check(self, sources, optional=()):
        return pre.check_sources(sources, set(optional), self.root / "coco", self.root / "reports", self.root / "raw")

    def test_all_good(self):
        self._src("a")
        fails, warns, _ = self._check(["a"])
        self.assertEqual((fails, warns), ([], []))

    def test_missing_source_fails_unless_optional(self):
        self._src("a")
        fails, _, _ = self._check(["a", "rf_shoes"])
        self.assertTrue(any("rf_shoes: missing" in f for f in fails))
        fails, warns, _ = self._check(["a", "shel5k"], optional=["shel5k"])
        self.assertEqual(fails, [])
        self.assertTrue(any("shel5k" in w for w in warns))

    def test_non_commercial_fails(self):
        self._src("a", commercial="no")
        fails, _, _ = self._check(["a"])
        self.assertTrue(any("not commercial-OK" in f for f in fails))

    def test_unmapped_raw_class_fails(self):
        self._src("a", unknown={"boot_unknown": 12})
        fails, _, _ = self._check(["a"])
        self.assertTrue(any("nobody mapped" in f and "boot_unknown" in f for f in fails))

    def test_floors(self):
        fails = pre.check_floors({"improper_footwear": 1499, "gloves": 2500}, {"improper_footwear": 1500, "gloves": 2000})
        self.assertEqual(len(fails), 1)
        self.assertIn("improper_footwear", fails[0])
        self.assertEqual(pre.check_floors({}, {"gloves": 2000}), ["gloves: 0 train boxes < floor 2000"])

    def test_split_share(self):  # re-check B3
        rep = {"train": {"images": 800}, "valid": {"images": 100}, "test": {"images": 100},
               "links": {"link_groups": 5, "sites_moved": 2}}
        fails, line = pre.check_split_share(rep)
        self.assertEqual(fails, [])
        self.assertIn("train share 0.80", line)
        self.assertIn("sites_moved", line)
        rep["train"]["images"] = 400
        rep["test"]["images"] = 500
        fails, _ = pre.check_split_share(rep)
        self.assertEqual(len(fails), 1)
        self.assertIn("LINK_DIST", fails[0])
        self.assertEqual(len(pre.check_split_share({})[0]), 1)  # empty report: train share 0


class TestLicenceDownload(unittest.TestCase):
    def _folder(self, files):
        td = tempfile.mkdtemp()
        for name, text in files.items():
            (Path(td) / name).write_text(text)
        return Path(td)

    def test_cc_by_full_text_ok(self):
        ok, v = pre.check_licence_download(self._folder(
            {"LICENSE.txt": "Attribution 4.0 International\n\n=======\nCreative Commons Corporation ..."}))
        self.assertTrue(ok)
        self.assertEqual(v["licence_short"], "CC-BY-4.0")

    def test_agpl_blocks_even_with_cc_by_readme(self):
        ok, v = pre.check_licence_download(self._folder({
            "README.md": "License: CC BY 4.0", "LICENSE": "GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3"}))
        self.assertFalse(ok)
        self.assertEqual(v["blocked_files"], ["LICENSE"])

    def test_nothing_found_is_not_ok(self):
        ok, _ = pre.check_licence_download(self._folder({"data.yaml": "names: [a]"}))
        self.assertFalse(ok)

    def test_missing_folder_is_not_ok(self):
        self.assertFalse(pre.check_licence_download(Path("/nonexistent/x"))[0])

    def test_mit_word_boundary(self):  # O8
        self.assertEqual(lic.verdict("Limited distribution"), (False, None))
        self.assertEqual(lic.verdict("MIT License"), (True, "MIT"))


class TestHelmetAudit(unittest.TestCase):
    def test_mean_best_iou(self):
        a = [[0.1, 0.1, 0.1, 0.1]]
        b = [[0.1, 0.1, 0.1, 0.1], [0.7, 0.7, 0.1, 0.1]]
        m, n = audit.mean_best_iou([(a, b)])
        self.assertAlmostEqual(m, 1.0)
        self.assertEqual(n, 1)
        hat_only = [[0.1, 0.1, 0.1, 0.05]]  # top half of the head box
        m, _ = audit.mean_best_iou([(hat_only, b)])
        self.assertAlmostEqual(m, 0.5)

    def test_decision(self):
        self.assertFalse(audit.helmet_decision(0.9, 0.5, 100)[0])
        self.assertTrue(audit.helmet_decision(0.5, 0.85, 100)[0])
        self.assertFalse(audit.helmet_decision(0.5, 0.4, 100)[0])   # alternative is worse: keep, check by hand
        self.assertFalse(audit.helmet_decision(0.5, 0.9, 5)[0])     # too few shared photos

    def test_sample_is_stable(self):
        boxes = [(f"f{i}", [i, 0, 1, 1]) for i in range(500)]
        self.assertEqual(audit.sample_boxes(boxes, 100), audit.sample_boxes(list(reversed(boxes)), 100))
        self.assertEqual(len(audit.sample_boxes(boxes, 100)), 100)


if __name__ == "__main__":
    unittest.main()
