import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from drone_pipeline.multisource.auair_import import import_auair


class AuairImporterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.row = {"image_name": "frame_x_000001.jpg", "image_width:": 1920.0, "image_height": 1080.0,
                    "platform": "Parrot Bebop 2", "time": {"year": 2019, "month": 8, "day": 29, "hour": 9, "min": 11, "sec": 11, "ms": 31000.0},
                    "longtitude": 10.1, "latitude": 56.2, "altitude": 15189.0,
                    "linear_x": .1, "linear_y": .2, "linear_z": -.1,
                    "angle_phi": .02, "angle_theta": .03, "angle_psi": 1.2,
                    "bbox": [{"left": 10, "top": 20, "width": 40, "height": 50, "class": 0}]}
        self.item = {"sample_id": "sample_test", "episode_id": "episode_test", "source_asset_id": "asset_image",
                     "source_metadata": {"pair_key": self.row["image_name"]}, "is_valid": True,
                     "image_info": {"width": 1920, "height": 1080}}
        self.path = self.root / "annotations.json"
        self.assets = [{"role": "state_annotation", "source_uri": self.path.as_uri(), "asset_id": "asset_annotation", "sha256": "a" * 64}]
        self.save([self.row])

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, rows):
        self.path.write_text(json.dumps({"annotations": rows, "categories": ["Human"], "licenses": [{"name": "BY-NC"}]}))
        self.assets[0]["sha256"] = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_raw_state_preserved_and_not_action(self):
        result = import_auair([self.item], self.assets, self.root / "products")[0]
        state = json.loads((self.root / "products/sample_test/source_state.json").read_text())
        self.assertEqual(state["raw_state"]["time"]["ms"], 31000.0)
        self.assertEqual(state["raw_state"]["altitude"], 15189.0)
        self.assertFalse(result["training_eligible"])
        self.assertFalse(result["alignment_info"]["time_sync_performed"])
        self.assertFalse(result["state_info"]["controls_present"])
        self.assertEqual(result["annotation_info"]["box_count"], 1)

    def test_exact_pair_missing_rejected(self):
        self.item["source_metadata"]["pair_key"] = "unrelated.jpg"
        with self.assertRaisesRegex(ValueError, "pair_missing_or_ambiguous"):
            import_auair([self.item], self.assets, self.root / "products")

    def test_duplicate_pair_rejected(self):
        self.save([self.row, self.row])
        with self.assertRaisesRegex(ValueError, "pair_missing_or_ambiguous"):
            import_auair([self.item], self.assets, self.root / "products")

    def test_invalid_box_rejected(self):
        row = copy.deepcopy(self.row)
        row["bbox"][0]["left"] = 1910
        self.save([row])
        with self.assertRaisesRegex(ValueError, "outside_native_image"):
            import_auair([self.item], self.assets, self.root / "products")

    def test_native_dimension_mismatch_rejected(self):
        self.item["image_info"]["width"] = 640
        with self.assertRaisesRegex(ValueError, "dimensions_mismatch"):
            import_auair([self.item], self.assets, self.root / "products")

    def test_registered_annotation_tampering_rejected(self):
        self.path.write_text(self.path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "changed_after_registration"):
            import_auair([self.item], self.assets, self.root / "products")


if __name__ == "__main__":
    unittest.main()
