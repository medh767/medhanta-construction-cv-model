"""pseudo_label.py apply with probation limits (R1) and the noise stop rule (R5), with a fake model."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pl = load_script("pseudo_label")
noise = load_script("noise_check")


class FakeDets:
    def __init__(self, rows):  # rows: (class_name, [x1, y1, x2, y2], score)
        self.xyxy = [r[1] for r in rows]
        self.confidence = [r[2] for r in rows]
        self.data = {"class_name": [r[0] for r in rows]}

    def __len__(self):
        return len(self.xyxy)


class TestApplyWithProbationLimits(unittest.TestCase):
    def test_probation_set_gets_teacher_helmets_and_keeps_its_own_out(self):
        with tempfile.TemporaryDirectory() as td:
            coco = Path(td) / "coco"
            coco.mkdir()
            img = {"id": 1, "file_name": "p/a.jpg", "width": 640, "height": 480, "source_id": "probation",
                   "labelled_categories": [1, 2, 3, 4], "pseudo_labelled_categories": []}
            human_helmet = {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "iscrowd": 0}
            (coco / "probation.json").write_text(json.dumps({"images": [img], "annotations": [human_helmet],
                                                             "categories": []}))
            thr = Path(td) / "thr.json"
            thr.write_text(json.dumps({"helmet": {"high": 0.6}, "no_helmet": {"high": 0.6}}))
            pl._load_teacher = lambda w: object()
            pl._predict = lambda model, path, threshold: FakeDets([
                ("helmet", [10, 10, 30, 30], 0.9),      # same place as the (untrusted) human box
                ("no_helmet", [100, 100, 130, 130], 0.4),  # unsure -> ignore box
            ])
            args = pl.argparse.Namespace(group="helmet", coco_dir=str(coco), raw_root=td, work_dir=td,
                                         weights="w.pth", thresholds=str(thr), high=0.7, low=0.3, only_sources=None,
                                         source_classes="probation:safety_shoes+improper_footwear", out_dir=None,
                                         max_images=0)
            pl.cmd_apply(args)
            d = json.loads((coco / "probation.pseudo.json").read_text())
            pseudo = [a for a in d["annotations"] if a.get("pseudo")]
            self.assertEqual(sorted((a["category_id"], a["iscrowd"]) for a in pseudo), [(1, 0), (2, 1)])
            self.assertEqual(d["images"][0]["pseudo_labelled_categories"], [1, 2])

    def test_source_that_labels_the_group_is_left_alone(self):
        with tempfile.TemporaryDirectory() as td:
            coco = Path(td) / "coco"
            coco.mkdir()
            img = {"id": 1, "file_name": "t/a.jpg", "width": 640, "height": 480, "source_id": "trusted",
                   "labelled_categories": [1, 2]}
            (coco / "trusted.json").write_text(json.dumps({"images": [img], "annotations": [], "categories": []}))
            pl._load_teacher = lambda w: object()
            pl._predict = lambda *a, **k: FakeDets([("helmet", [1, 1, 9, 9], 0.99)])
            args = pl.argparse.Namespace(group="helmet", coco_dir=str(coco), raw_root=td, work_dir=td,
                                         weights="w.pth", thresholds=str(Path(td) / "none.json"), high=0.7, low=0.3,
                                         only_sources=None, source_classes="", out_dir=str(Path(td) / "refine"),
                                         max_images=0)
            pl.cmd_apply(args)
            self.assertFalse((Path(td) / "refine" / "trusted.pseudo.json").exists())


class TestNoiseImpact(unittest.TestCase):
    def test_share_removed_per_class(self):
        images = [{"id": 1, "file_name": "x", "orig_file_name": "a/1.jpg", "source_id": "a"},
                  {"id": 2, "file_name": "y", "orig_file_name": "b/1.jpg", "source_id": "b"},
                  {"id": 3, "file_name": "z", "orig_file_name": "b/2.jpg", "source_id": "b"}]
        anns = [{"image_id": 1, "category_id": 4}, {"image_id": 2, "category_id": 4},
                {"image_id": 3, "category_id": 4}, {"image_id": 3, "category_id": 10},
                {"image_id": 1, "category_id": 4, "pseudo": True}]
        r = noise.noise_impact(images, anns, drop_sources={"a"}, flagged={"b/2.jpg"},
                               class_ids={"improper_footwear": 4, "gloves": 10})
        self.assertEqual(r["improper_footwear"], {"boxes": 3, "removed": 2, "share": 0.6667})
        self.assertEqual(r["gloves"]["share"], 1.0)


if __name__ == "__main__":
    unittest.main()
