import unittest

from eaacs_ppe.keypoints import box_ioa, box_iou, part_visibility, region_boxes


def standing_person():
    """COCO-17 keypoints of a 300 px tall worker standing at x~100."""
    k = [
        (100, 30), (95, 25), (105, 25), (90, 30), (110, 30),  # nose, eyes, ears
        (80, 60), (120, 60), (75, 100), (125, 100), (72, 140), (128, 140),  # shoulders, elbows, wrists
        (88, 150), (112, 150), (88, 220), (112, 220), (88, 290), (112, 290),  # hips, knees, ankles
    ]
    return k, [0.9] * 17


class TestRegions(unittest.TestCase):
    def test_regions_present_and_inside_image(self):
        k, s = standing_person()
        r = region_boxes((60, 5, 140, 305), k, s, 640, 480)
        self.assertEqual(len(r["head"]), 1)
        self.assertEqual(len(r["torso"]), 1)
        self.assertEqual(len(r["hands"]), 2)
        self.assertEqual(len(r["feet"]), 2)
        for boxes in r.values():
            for x1, y1, x2, y2 in boxes:
                self.assertTrue(0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480)

    def test_head_box_contains_helmet_area(self):
        k, s = standing_person()
        head = region_boxes((60, 5, 140, 305), k, s, 640, 480)["head"][0]
        helmet = (88, 2, 112, 20)  # above the eyes
        self.assertGreater(box_ioa(helmet, head), 0.9)

    def test_hidden_feet_give_no_feet_crop(self):
        k, s = standing_person()
        s[15] = s[16] = 0.05
        r = region_boxes((60, 5, 140, 305), k, s, 640, 480)
        self.assertEqual(r["feet"], [])
        self.assertLess(part_visibility(s)["feet"], 0.3)

    def test_head_fallback_when_face_hidden(self):
        k, s = standing_person()
        for i in range(5):
            s[i] = 0.0
        r = region_boxes((60, 5, 140, 305), k, s, 640, 480)
        self.assertEqual(len(r["head"]), 1)  # top of person box

    def test_iou(self):
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
        self.assertEqual(box_iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)


if __name__ == "__main__":
    unittest.main()
