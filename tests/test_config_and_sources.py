import unittest

from eaacs_ppe.config import load_classes, load_sources, load_zones, parse_mapping_value

VALID_METHODS = {"hf", "roboflow", "kaggle", "url", "gdrive", "manual"}
VALID_FORMATS = {"coco", "yolo", "voc", "fiftyone", "other"}


class TestClasses(unittest.TestCase):
    def setUp(self):
        self.cc = load_classes()

    def test_ids_fixed(self):
        self.assertEqual(self.cc.name_to_id["helmet"], 1)
        self.assertEqual(self.cc.name_to_id["gloves"], 10)
        self.assertEqual(self.cc.name_to_id["person"], 11)
        self.assertEqual(len(self.cc.categories), 11)

    def test_items_reference_categories(self):
        for item, cfg in self.cc.items.items():
            self.assertIn(cfg["positive"], self.cc.name_to_id, item)
            if cfg["negative"]:
                self.assertIn(cfg["negative"], self.cc.name_to_id, item)
        for region, cfg in self.cc.regions.items():
            for it in cfg["items"]:
                self.assertIn(it, self.cc.items, region)

    def test_default_mapping_valid(self):
        for raw, val in self.cc.default_mapping.items():
            parse_mapping_value(val, self.cc.name_to_id)

    def test_map_raw(self):
        m = self.cc.map_raw("NO-Hardhat")
        self.assertEqual((m.kind, m.category), ("category", "no_helmet"))
        m = self.cc.map_raw("NO-Safety Vest")
        self.assertEqual((m.kind, m.item, m.status), ("hint", "vest", "not_worn"))
        self.assertEqual(self.cc.map_raw("Safety Cone").kind, "drop")
        self.assertEqual(self.cc.map_raw("something new").kind, "drop")
        # our own names map to themselves (own data)
        self.assertEqual(self.cc.map_raw("improper_footwear").category, "improper_footwear")
        # per-source override wins, case-insensitive
        self.assertEqual(self.cc.map_raw("Boots", {"boots": "safety_shoes"}).category, "safety_shoes")
        self.assertEqual(self.cc.map_raw("person", {"person": "no_helmet"}).category, "no_helmet")

    def test_teacher_groups(self):
        for g, names in self.cc.teacher_groups.items():
            for n in names:
                self.assertIn(n, self.cc.name_to_id, g)


class TestSources(unittest.TestCase):
    def test_sources_yaml_consistent(self):
        cc = load_classes()
        sources = load_sources()
        self.assertGreater(len(sources), 20)
        for sid, s in sources.items():
            with self.subTest(source=sid):
                for key in ("name", "licence", "commercial_use_ok", "use", "labels", "format", "download",
                            "needs_account"):
                    self.assertIn(key, s)
                self.assertIn(s["use"], {"product", "trial", "no"})
                self.assertIn(s["download"]["method"], VALID_METHODS)
                self.assertIn(s["format"], VALID_FORMATS)
                self.assertIn(s["commercial_use_ok"], {True, False, "unverified"})
                for n in s["labels"]:
                    self.assertIn(n, cc.name_to_id)
                for raw, val in (s.get("class_map") or {}).items():
                    parse_mapping_value(val, cc.name_to_id)
                if s["commercial_use_ok"] is False:
                    self.assertNotEqual(s["use"], "product", "non-commercial source marked for product")
                m = s["download"]["method"]
                if m == "roboflow":
                    self.assertTrue(s["needs_account"])
                    self.assertIn("workspace", s["download"])
                    self.assertIn("project", s["download"])
                if m == "kaggle":
                    self.assertIn("slug", s["download"])
                if m == "hf":
                    self.assertIn("repo", s["download"])

    def test_sh17_not_product(self):
        self.assertEqual(load_sources()["sh17"]["use"], "trial")


class TestZones(unittest.TestCase):
    def test_zone_rules_items_valid(self):
        cc = load_classes()
        z = load_zones()
        self.assertIn(z["default_zone"], z["zone_rules"])
        for zone, req in z["zone_rules"].items():
            for it in req:
                self.assertIn(it, cc.items, zone)
        for cam in z["cameras"].values():
            for zone in cam["zones"]:
                self.assertIn(zone["name"], z["zone_rules"])


if __name__ == "__main__":
    unittest.main()
