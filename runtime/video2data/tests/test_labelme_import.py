"""Synthetic Labelme contract tests; fixtures are not actual TTPLA data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from video2data.common.storage.local import sha256
from video2data.multisource.labelme_import import import_labelme


class LabelmeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs"
        self.output = self.root / "media"
        self.inputs.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self, key="synthetic_a"):
        source = self.inputs / (key + ".jpg")
        Image.new("RGB", (64, 48), "white").save(source)
        native = self.output / key / "image.png"
        native.parent.mkdir(parents=True)
        Image.open(source).save(native)
        document = {"version": "synthetic", "imagePath": source.name, "imageWidth": 64, "imageHeight": 48,
                    "shapes": [{"label": "cable", "shape_type": "polygon", "group_id": None,
                                "points": [[0, 0], [64, 0], [32, 48]]}]}
        annotation = self.inputs / (key + ".json")
        annotation.write_text(json.dumps(document))
        item = {"sample_id": key, "source_asset_id": "image_" + key, "file_path": str(source),
                "source_metadata": {"pair_key": key}, "is_valid": True, "image_info": {"width": 64, "height": 48},
                "modalities": ["image"], "usage_eligibility": {"pipeline_review": "passed"}}
        asset = {"role": "annotation", "asset_id": "annotation_" + key, "source_uri": annotation.as_uri(),
                 "sha256": sha256(annotation), "source_metadata": {"pair_key": key}}
        return item, asset, document, annotation, native

    def update(self, asset, document, annotation):
        annotation.write_text(json.dumps(document))
        asset["sha256"] = sha256(annotation)

    def run_one(self, item, assets):
        return import_labelme([item], assets, self.output)[0]

    def test_native_import_raw_bytes_overlay_and_safety_flags(self):
        item, asset, _, annotation, native = self.fixture()
        before = sha256(native)
        result = self.run_one(item, [asset])
        folder = native.parent
        self.assertEqual(result["annotation_status"], "source_imported")
        self.assertEqual((folder / "labelme_source.json").read_bytes(), annotation.read_bytes())
        normalized = json.loads((folder / "normalized_polygons.json").read_text())
        self.assertEqual(normalized["coordinate_schema"], "coordinate_native_pixels")
        self.assertEqual(normalized["polygons"][0]["category"], "cable")
        self.assertEqual(normalized["text_caption"], "not_provided")
        self.assertFalse(result["annotation_info"]["caption_generated"])
        self.assertFalse(result["training_eligible"])
        self.assertEqual(result["rights_status"], "needs_review")
        self.assertEqual(sha256(native), before)
        self.assertTrue((folder / "labelme_overlay_qa.png").is_file())

    def test_wrong_pair_never_attached_and_readable_image_preserved(self):
        item, _, _, _, _ = self.fixture()
        _, other, _, _, _ = self.fixture("synthetic_b")
        result = self.run_one(item, [other])
        self.assertTrue(result["is_valid"])
        self.assertEqual(result["labelme_info"]["reason"], "labelme_annotation_missing")
        self.assertEqual(result["usage_eligibility"]["pipeline_review"], "passed")
        self.assertEqual(result["usage_eligibility"]["annotation"], "blocked")

    def test_basename_mismatch_and_dimensions_mismatch(self):
        for change, reason in (({"imagePath": "another.jpg"}, "labelme_image_basename_mismatch"),
                               ({"imageWidth": 63}, "labelme_annotation_dimensions_mismatch")):
            with self.subTest(change=change):
                key = "synthetic_" + next(iter(change))
                item, asset, document, annotation, _ = self.fixture(key)
                document.update(change)
                self.update(asset, document, annotation)
                result = self.run_one(item, [asset])
                self.assertEqual(result["labelme_info"]["reason"], reason)
                self.assertTrue(result["is_valid"])
                self.assertTrue((self.output / key / "labelme_source.json").is_file())

    def test_nonfinite_and_outside_points_rejected(self):
        for index, points in enumerate(([[0, 0], [float("nan"), 0], [32, 20]], [[0, 0], [65, 0], [32, 20]])):
            item, asset, document, annotation, _ = self.fixture("synthetic_points_" + str(index))
            document["shapes"][0]["points"] = points
            self.update(asset, document, annotation)
            result = self.run_one(item, [asset])
            self.assertEqual(result["annotation_status"], "needs_review")
            self.assertTrue(result["is_valid"])

    def test_short_and_degenerate_polygon_rejected(self):
        for index, points in enumerate(([[0, 0], [20, 0]], [[0, 0], [10, 0], [20, 0]])):
            item, asset, document, annotation, _ = self.fixture("synthetic_degenerate_" + str(index))
            document["shapes"][0]["points"] = points
            self.update(asset, document, annotation)
            self.assertEqual(self.run_one(item, [asset])["annotation_status"], "needs_review")

    def test_wrong_shape_type_not_silently_converted(self):
        item, asset, document, annotation, _ = self.fixture()
        document["shapes"][0]["shape_type"] = "rectangle"
        self.update(asset, document, annotation)
        result = self.run_one(item, [asset])
        self.assertEqual(result["labelme_info"]["reason"], "labelme_shape_type_not_polygon")

    def test_source_hash_mismatch_not_imported(self):
        item, asset, _, annotation, _ = self.fixture()
        annotation.write_text('{"changed":true}')
        result = self.run_one(item, [asset])
        self.assertEqual(result["labelme_info"]["reason"], "labelme_annotation_hash_mismatch")
        self.assertFalse((self.output / item["sample_id"] / "labelme_source.json").exists())

    def test_huge_coordinate_and_symlink_sidecar_isolated(self):
        item, asset, document, annotation, _ = self.fixture()
        document["shapes"][0]["points"][1][0] = 10 ** 1000
        self.update(asset, document, annotation)
        result = self.run_one(item, [asset])
        self.assertTrue(result["is_valid"])
        self.assertEqual(result["labelme_info"]["reason"], "labelme_polygon_coordinate_not_finite_number")
        alias = annotation.with_name("synthetic_alias.json")
        alias.symlink_to(annotation)
        asset["source_uri"] = alias.as_uri()
        result = self.run_one(item, [asset])
        self.assertEqual(result["labelme_info"]["reason"], "labelme_annotation_unsafe_or_too_large")

    def test_duplicates_and_cross_version_blocked(self):
        item, asset, _, _, _ = self.fixture()
        result = self.run_one(item, [asset, dict(asset)])
        self.assertEqual(result["labelme_info"]["reason"], "labelme_annotation_ambiguous")
        item["source_metadata"]["source_version"] = "rev_a"
        asset["source_metadata"]["source_version"] = "rev_b"
        self.assertEqual(self.run_one(item, [asset])["labelme_info"]["reason"], "labelme_pair_dataset_or_version_mismatch")

    def test_malformed_json_preserved_as_raw_not_label(self):
        item, asset, _, annotation, _ = self.fixture()
        annotation.write_bytes(b"not JSON synthetic fixture")
        asset["sha256"] = sha256(annotation)
        result = self.run_one(item, [asset])
        self.assertEqual(result["labelme_info"]["reason"], "labelme_annotation_json_invalid")
        self.assertEqual((self.output / item["sample_id"] / "labelme_source.json").read_bytes(), annotation.read_bytes())

    def test_repeat_import_is_deterministic_and_original_item_not_mutated(self):
        item, asset, _, _, native = self.fixture()
        first = self.run_one(item, [asset])
        before = {p.name: sha256(p) for p in native.parent.iterdir() if p.is_file()}
        second = self.run_one(item, [asset])
        self.assertEqual(before, {p.name: sha256(p) for p in native.parent.iterdir() if p.is_file()})
        self.assertEqual(first["labelme_info"], second["labelme_info"])
        self.assertNotIn("labelme_info", item)


if __name__ == "__main__":
    unittest.main()
