import unittest

from eaacs_ppe.config import NOT_VISIBLE, NOT_WORN, WORN
from eaacs_ppe.fusion import (
    ItemEvidence,
    TrackVoter,
    attach_items_to_workers,
    decide_item,
    point_in_polygon,
    zone_decision,
    zone_of,
)


class TestDecideItem(unittest.TestCase):
    def test_detector_helmet_worn(self):
        st, conf = decide_item("helmet", ItemEvidence(det_pos=0.9, visibility=0.9), 200, True)
        self.assertEqual(st, WORN)
        self.assertGreater(conf, 0.5)

    def test_no_helmet_visible_is_not_worn(self):
        st, _ = decide_item("helmet", ItemEvidence(det_neg=0.8, visibility=0.9), 200, True)
        self.assertEqual(st, NOT_WORN)

    def test_no_helmet_but_head_hidden_is_not_visible(self):
        st, _ = decide_item("helmet", ItemEvidence(det_neg=0.8, visibility=0.1), 200, True)
        self.assertEqual(st, NOT_VISIBLE)

    def test_helmet_seen_even_if_face_hidden(self):
        # seen from behind: helmet box found, face keypoints weak -> still worn
        st, _ = decide_item("helmet", ItemEvidence(det_pos=0.85, visibility=0.1), 200, True)
        self.assertEqual(st, WORN)

    def test_absence_rule_vest(self):
        # vest has no negative detector class: visible torso + no vest + big worker -> not worn
        st, _ = decide_item("vest", ItemEvidence(visibility=0.9), 200, False)
        self.assertEqual(st, NOT_WORN)

    def test_absence_rule_needs_size(self):
        st, _ = decide_item("gloves", ItemEvidence(visibility=0.9), 60, False)  # far worker, small hands
        self.assertEqual(st, NOT_VISIBLE)

    def test_absence_not_used_for_helmet_without_crop(self):
        st, _ = decide_item("helmet", ItemEvidence(visibility=0.9), 200, True)
        self.assertEqual(st, NOT_VISIBLE)

    def test_crop_classifier_drives_decision(self):
        st, _ = decide_item("mask", ItemEvidence(crop=(0.05, 0.9, 0.05), visibility=0.9), 200, False)
        self.assertEqual(st, NOT_WORN)
        st, _ = decide_item("mask", ItemEvidence(crop=(0.9, 0.05, 0.05), visibility=0.9), 200, False)
        self.assertEqual(st, WORN)
        st, _ = decide_item("mask", ItemEvidence(crop=(0.1, 0.1, 0.8), visibility=0.9), 200, False)
        self.assertEqual(st, NOT_VISIBLE)


class TestAttach(unittest.TestCase):
    def test_helmet_in_hand_not_attached_to_head(self):
        w = {"regions": {"head": [(100, 0, 160, 60)], "hands": [(60, 150, 90, 180)]},
             "evidence": {"helmet": ItemEvidence(), "gloves": ItemEvidence()}}
        ci = {"helmet": ("helmet", "positive"), "no_helmet": ("helmet", "negative")}
        attach_items_to_workers([{"box": (60, 150, 90, 180), "category": "helmet", "score": 0.9}], [w], ci)
        self.assertEqual(w["evidence"]["helmet"].det_pos, 0.0)
        attach_items_to_workers([{"box": (110, 5, 150, 40), "category": "helmet", "score": 0.8}], [w], ci)
        self.assertAlmostEqual(w["evidence"]["helmet"].det_pos, 0.8)

    def test_box_goes_to_best_worker(self):
        mk = lambda x: {"regions": {"head": [(x, 0, x + 50, 50)]}, "evidence": {"helmet": ItemEvidence()}}  # noqa: E731
        a, b = mk(0), mk(40)
        ci = {"no_helmet": ("helmet", "negative")}
        attach_items_to_workers([{"box": (45, 5, 85, 45), "category": "no_helmet", "score": 0.7}], [a, b], ci)
        self.assertEqual(a["evidence"]["helmet"].det_neg, 0.0)
        self.assertAlmostEqual(b["evidence"]["helmet"].det_neg, 0.7)


class TestVoter(unittest.TestCase):
    def test_majority_over_window(self):
        v = TrackVoter(window_s=2.0, min_visible=3)
        for i in range(10):
            st = NOT_WORN if i % 5 else WORN  # 8 of 10 not worn
            v.add(1, i * 0.2, {"helmet": (st, 0.9)})
        self.assertEqual(v.decide(1)["helmet"][0], NOT_WORN)

    def test_old_frames_drop_out(self):
        v = TrackVoter(window_s=2.0, min_visible=3)
        for i in range(10):
            v.add(1, i * 0.2, {"vest": (NOT_WORN, 0.9)})
        for i in range(10, 25):
            v.add(1, i * 0.2, {"vest": (WORN, 0.9)})
        self.assertEqual(v.decide(1)["vest"][0], WORN)

    def test_too_few_visible(self):
        v = TrackVoter(min_visible=3)
        v.add(2, 0.0, {"gloves": (NOT_WORN, 0.9)})
        v.add(2, 0.1, {"gloves": (NOT_VISIBLE, 0.5)})
        self.assertEqual(v.decide(2)["gloves"][0], NOT_VISIBLE)

    def test_split_vote_needs_check(self):
        v = TrackVoter(min_visible=3, not_worn_share=0.6)
        for i, st in enumerate([WORN, NOT_WORN, WORN, NOT_WORN, NOT_WORN]):  # 60/40 weighted equally -> 0.6
            v.add(3, i * 0.1, {"helmet": (st, 0.5 if st == WORN else 0.4)})
        # not_worn share = 1.2 / 2.2 = 0.545 -> between 0.5 and 0.6 -> not_visible
        self.assertEqual(v.decide(3)["helmet"][0], NOT_VISIBLE)


class TestZones(unittest.TestCase):
    def test_point_in_polygon(self):
        sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
        self.assertTrue(point_in_polygon(0.5, 0.5, sq))
        self.assertFalse(point_in_polygon(1.5, 0.5, sq))

    def test_zone_of_uses_feet_and_last_wins(self):
        zones = [{"name": "roads", "polygon": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]},
                 {"name": "weld", "polygon": [[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 1]]}]
        self.assertEqual(zone_of((10, 10, 30, 90), 100, 100, zones), "roads")
        self.assertEqual(zone_of((70, 10, 90, 90), 100, 100, zones), "weld")
        self.assertEqual(zone_of((10, 0, 30, 20), 100, 100, zones), "general")

    def test_zone_decision(self):
        s = {"helmet": (WORN, 0.9), "footwear": (NOT_VISIBLE, 0.0), "harness": (NOT_WORN, 0.8)}
        self.assertEqual(zone_decision(s, ["helmet", "footwear", "harness"])["decision"], "non_compliant")
        self.assertEqual(zone_decision(s, ["helmet", "footwear"])["decision"], "needs_check")
        self.assertEqual(zone_decision(s, ["helmet"])["decision"], "compliant")


if __name__ == "__main__":
    unittest.main()
