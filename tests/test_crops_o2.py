"""Person-box crops (O2, no pose model) and the per-person decision metrics."""

import importlib.util
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mc = load("scripts/make_crops.py", "_make_crops")
ec = load("eval/eval_crops.py", "_eval_crops")


class TestBoxRegions(unittest.TestCase):
    def test_feet_and_hands_from_person_box(self):
        regions, vis = mc.box_regions((100, 100, 200, 500), 1000, 1000)
        fx1, fy1, fx2, fy2 = regions["feet"][0]
        self.assertEqual((fx1, fy1, fx2, fy2), (90, 420, 210, 520))
        hx1, hy1, hx2, hy2 = regions["hands"][0]
        self.assertEqual((hy1, hy2), (220, 420))
        self.assertEqual(vis["feet"], 1.0)

    def test_feet_cut_by_image_bottom_not_visible(self):
        regions, vis = mc.box_regions((0, 100, 100, 999), 640, 1000)
        self.assertEqual(vis["feet"], 0.0)
        self.assertGreaterEqual(regions["hands"][0][0], 0.0)  # clipped to the image

    def test_shoe_box_falls_in_feet_region(self):
        from eaacs_ppe.keypoints import box_ioa
        regions, _ = mc.box_regions((100, 100, 200, 500), 1000, 1000)
        shoe = (120, 470, 160, 500)
        self.assertGreaterEqual(box_ioa(shoe, regions["feet"][0]), 0.5)


class TestDecisionMetrics(unittest.TestCase):
    def test_metrics(self):
        m = ec.decision_metrics([(1, "not_worn"), (1, "worn"), (0, "worn"), (0, "not_worn"), (0, "not_visible")])
        self.assertEqual(m["not_worn_recall"], 0.5)
        self.assertEqual(m["not_worn_precision"], 0.5)
        self.assertEqual(m["false_alarm_on_worn"], 1)
        self.assertEqual(m["needs_check_share"], 0.2)

    def test_detector_evidence_inside_region_only(self):
        dets = [{"bbox": [120, 470, 40, 30], "category_id": 4, "score": 0.8},
                {"bbox": [600, 600, 40, 30], "category_id": 3, "score": 0.9}]
        self.assertEqual(ec.detector_evidence(dets, [90, 420, 210, 520], 3, 4), (0.0, 0.8))


if __name__ == "__main__":
    unittest.main()
