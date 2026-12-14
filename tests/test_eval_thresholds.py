"""Operating-point evaluation (review R7): matching, per-class threshold at precision >= 0.95,
counts with bootstrap intervals, image-level presence. Pure Python, no pycocotools."""

import importlib.util
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("_evaluate", REPO / "eval" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


class TestMatching(unittest.TestCase):
    def test_tp_fp_and_ignore_region(self):
        gts = [[0, 0, 10, 10]]
        crowds = [[100, 100, 50, 50]]
        dets = [(0.9, [0, 0, 10, 10]), (0.8, [0, 0, 10, 10]), (0.7, [110, 110, 10, 10]), (0.6, [300, 300, 5, 5])]
        m = ev.match_image(gts, crowds, dets)
        self.assertEqual(m, [(0.9, True), (0.8, False), (0.6, False)])  # 0.7 sits in the ignore region


def _matches(spec):
    """spec: per image (n_gt, [(score, tp), ...])"""
    return [{"image_id": k, "n_gt": n, "dets": d} for k, (n, d) in enumerate(spec)]


class TestThreshold(unittest.TestCase):
    def test_highest_recall_at_target_precision(self):
        # 20 true boxes; scores 0.99..0.80 are TP, one FP at 0.85, then a cluster of FPs low down
        dets = [(round(0.99 - 0.01 * k, 2), True) for k in range(20)]
        dets.append((0.855, False))
        dets += [(0.5, False)] * 5 + [(0.45, True)]
        m = _matches([(21, dets)])
        r = ev.choose_threshold(m, 0.95)
        self.assertTrue(r["target_met"])
        self.assertEqual(r["threshold"], 0.8)
        self.assertEqual(r["recall"], round(20 / 21, 4))
        self.assertGreaterEqual(r["precision"], 0.95)

    def test_unreachable_target_falls_back_to_best_f1(self):
        m = _matches([(2, [(0.9, False), (0.8, True), (0.7, True)])])
        r = ev.choose_threshold(m, 0.95)
        self.assertFalse(r["target_met"])
        self.assertEqual(r["threshold"], 0.7)

    def test_tied_scores_are_one_threshold(self):
        m = _matches([(2, [(0.9, True), (0.9, False), (0.9, True)])])
        r = ev.choose_threshold(m, 0.6)
        self.assertEqual((r["threshold"], r["recall"]), (0.9, 1.0))


class TestReport(unittest.TestCase):
    def test_counts_and_image_presence(self):
        m = _matches([(1, [(0.9, True)]),            # item present, found
                      (1, [(0.2, True)]),            # present, below threshold -> missed
                      (0, [(0.95, False)]),          # absent, false alarm
                      (0, [])])                      # absent, quiet
        rows = ev.counts_at(m, 0.5)
        self.assertEqual(rows, [(1, 0, 0, True, True), (0, 0, 1, True, False),
                                (0, 1, 0, False, True), (0, 0, 0, False, False)])
        rep = ev.bootstrap_report(rows, n_boot=200)
        self.assertEqual(rep["recall"]["value"], 0.5)
        self.assertEqual(rep["precision"]["value"], 0.5)
        self.assertEqual(rep["image_recall"]["value"], 0.5)
        self.assertEqual(rep["image_specificity"]["value"], 0.5)
        self.assertEqual(rep["counts"], {"tp": 1, "fp": 1, "fn": 1, "images": 4, "images_with_item": 2})
        lo, hi = rep["recall"]["ci95"]
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(hi, 0.5)

    def test_bootstrap_is_reproducible(self):
        rows = [(1, 0, 0, True, True)] * 30 + [(0, 1, 1, True, True)] * 3
        self.assertEqual(ev.bootstrap_report(rows, 100), ev.bootstrap_report(rows, 100))

    def test_partial_labels_only_scored_where_labelled(self):
        gt = {"images": [{"id": 1, "labelled_categories": [1]}, {"id": 2, "labelled_categories": [5]}],
              "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]}], "categories": []}
        res = [{"image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}]  # helmet on vest-only image
        m = ev.per_image_matches(gt, res, 1)
        self.assertEqual([x["image_id"] for x in m], [1])

    def test_mean_ap_skips_nan_and_filters_classes(self):
        rep = {"all": {"helmet": {"AP50": 0.9, "AP50_95": 0.6}, "vest": {"AP50": float("nan"), "AP50_95": float("nan")},
                       "mask": {"AP50": 0.1, "AP50_95": 0.1}, "_mean": {}}}
        self.assertEqual(ev.mean_ap(rep, ["helmet", "vest"]), (0.9, 0.6))


if __name__ == "__main__":
    unittest.main()
