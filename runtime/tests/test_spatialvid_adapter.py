"""Synthetic contract tests only; no SpatialVID files are represented as real."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from common.storage.local import sha256
from drone_pipeline.multisource.operators import validate_frame_pts, map_model_pts, quality_and_convert
from drone_pipeline.multisource.spatialvid import parse_indexes, import_spatialvid


def frames(*values):
    return [{"best_effort_timestamp_time": value} for value in values]


class PtsTests(unittest.TestCase):
    def test_missing_pts_does_not_shift_frame_number(self):
        with self.assertRaisesRegex(ValueError, "source_pts_missing"):
            validate_frame_pts(frames("0", None, ".08"))

    def test_nonfinite_pts_rejected(self):
        for value in ("nan", "inf", "-inf", "bad"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nonfinite"):
                validate_frame_pts(frames("0", value))

    def test_duplicate_and_reversed_pts_rejected(self):
        for values in (("0", "0"), (".1", "0")):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "nonmonotonic"):
                validate_frame_pts(frames(*values))

    def test_true_decoded_index_and_nonzero_origin(self):
        mapped = map_model_pts(frames("90.0", "90.04", "90.08"), frames("0", ".08"))
        self.assertEqual([r["source_frame_index"] for r in mapped], [0, 2])
        self.assertEqual(mapped[1]["source_pts_seconds"], "90.08")
        self.assertFalse(mapped[1]["exact_decode_identity_verified"])

    def test_model_invalid_pts_rejected(self):
        with self.assertRaisesRegex(ValueError, "model_pts_missing"):
            map_model_pts(frames("0", ".04"), frames(None))

    def test_media_operator_reports_specific_pts_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            item = {"is_valid": True, "sample_id": "synthetic", "episode_id": "synthetic_episode",
                    "data_type": "video", "file_path": "synthetic_not_a_dataset.mp4"}
            probe = {"streams": [{"width": 64, "height": 48, "duration": "1", "avg_frame_rate": "25/1"}],
                     "format": {"duration": "1"}}
            with patch("drone_pipeline.multisource.operators.run_checked", side_effect=[
                    json.dumps(probe).encode(), b"", json.dumps({"frames": frames("0", None)}).encode()]):
                result = quality_and_convert(item, Path(tmp), "video_wm", {})
            self.assertFalse(result["is_valid"])
            self.assertEqual(result["invalid_reason"][0]["code"], "source_pts_missing")
            self.assertFalse((Path(tmp)/"synthetic/clip.mp4").exists())


class SpatialvidSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs = self.root / "synthetic_inputs"
        self.products = self.root / "synthetic_products"
        self.inputs.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self, clip="synthetic_clip_a", indexes="000000.png 0\n000001.png 6\n000002.png 12\n"):
        folder = self.inputs / clip
        folder.mkdir()
        (folder/"caption.json").write_text(json.dumps({"SceneSummary": "SYNTHETIC FIXTURE " + clip}))
        (folder/"indexes.txt").write_text(indexes)
        pose = np.zeros((3, 7), dtype=np.float32)
        pose[:, 0] = [0, .1, .2]
        pose[:, 6] = 1
        np.save(folder/"poses.npy", pose)
        intrinsic = np.array([[.5, .5, .5, .5], [.6, .6, .5, .5], [.7, .7, .5, .5]], dtype=np.float32)
        np.save(folder/"intrinsics.npy", intrinsic)
        (folder/"instructions.json").write_text(json.dumps({"0->2": ["Truck Right"]}))
        sample = "sample_" + clip
        destination = self.products / sample
        destination.mkdir(parents=True)
        (destination/"source_pts.json").write_text(json.dumps([str(i*.04) for i in range(20)]))
        item = {"sample_id": sample, "source_asset_id": "video_"+clip, "is_valid": True,
                "training_eligible": False, "modalities": ["video"],
                "source_metadata": {"clip_id": clip, "group_id": "synthetic_group", "source_version": "synthetic_rev"}}
        assets = []
        for role, filename in (("caption", "caption.json"), ("indexes", "indexes.txt"), ("pose", "poses.npy"),
                               ("intrinsics", "intrinsics.npy"), ("instructions", "instructions.json")):
            path = folder / filename
            assets.append({"asset_id": role+"_"+clip, "source_uri": path.as_uri(), "sha256": sha256(path),
                           "role": role, "source_metadata": dict(item["source_metadata"])})
        return item, assets, folder, destination

    def test_second_index_column_and_raw_label_preserved(self):
        rows = parse_indexes("000000.png 0\n000001.png 6\n")
        self.assertEqual(rows[1]["source_video_frame_index"], 6)
        self.assertEqual(rows[1]["source_annotation_label"], "000001.png")
        self.assertEqual(rows[1]["source_line"], "000001.png 6")

    def test_comment_header_is_preserved_in_raw_and_not_counted_as_a_frame(self):
        rows = parse_indexes('# total 2 indexes\n0 0\n1 11\n')
        self.assertEqual([r['source_video_frame_index'] for r in rows], [0, 11])
        self.assertEqual([r['source_line_number'] for r in rows], [2, 3])

    def test_declared_index_count_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'indexes_declared_count_mismatch'):
            parse_indexes('# total 3 indexes\n0 0\n1 11\n')

    def test_native_header_roundtrip_with_sidecar_import(self):
        item, assets, folder, destination = self.fixture(indexes='# total 3 indexes\n0 0\n1 6\n2 12\n')
        result = import_spatialvid([item], assets, self.products)[0]
        self.assertEqual(result['spatialvid_info']['status'], 'source_imported')
        self.assertEqual(result['spatialvid_info']['importer_version'], '0.2.0')
        self.assertEqual((destination/'spatialvid_source/indexes.txt').read_bytes(), (folder/'indexes.txt').read_bytes())

    def test_indexes_one_column_and_bad_order_rejected(self):
        for text in ("0\n6\n", "a 6\nb 6", "a 6\nb 0", "a -1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_indexes(text)

    def test_native_pose_intrinsics_and_safety_flags(self):
        item, assets, folder, destination = self.fixture()
        result = import_spatialvid([item], assets, self.products)[0]
        self.assertEqual(result["spatialvid_info"]["status"], "source_imported")
        self.assertEqual(result["spatialvid_info"]["pose_transform_direction"], "w2c")
        self.assertEqual(result["spatialvid_info"]["quaternion_order"], "xyzw")
        self.assertFalse(result["spatialvid_info"]["metric_ground_truth"])
        self.assertFalse(result["training_eligible"])
        self.assertEqual(result["usage_eligibility"]["action_wma"], "blocked")
        with np.load(destination/"spatialvid_sidecars.npz", allow_pickle=False) as output:
            self.assertEqual(output["source_frame_index"].tolist(), [0, 6, 12])
            np.testing.assert_array_equal(output["normalized_intrinsics_fx_fy_cx_cy"], np.load(folder/"intrinsics.npy"))
            np.testing.assert_array_equal(output["source_pose_w2c_tx_ty_tz_qx_qy_qz_qw"], np.load(folder/"poses.npy"))
        rows = [json.loads(line) for line in (destination/"spatialvid_frame_mapping.jsonl").read_text().splitlines()]
        self.assertEqual(rows[1]["source_pts_seconds"], str(6*.04))
        annotations = json.loads((destination/"spatialvid_source_annotations.json").read_text())
        self.assertEqual(annotations["instruction_index_basis"], "unconfirmed")
        self.assertEqual(annotations["instructions_raw"], {"0->2": ["Truck Right"]})
        self.assertEqual((destination/"spatialvid_source/indexes.txt").read_bytes(), (folder/"indexes.txt").read_bytes())

    def test_two_clips_never_share_sidecars(self):
        a, aa, _, _ = self.fixture()
        b, bb, _, _ = self.fixture("synthetic_clip_b")
        results = import_spatialvid([a, b], aa+bb, self.products)
        for result, clip in zip(results, ("synthetic_clip_a", "synthetic_clip_b")):
            self.assertTrue(all(asset.endswith(clip) for asset in result["spatialvid_info"]["source_asset_ids"].values()))

    def test_missing_sidecar_does_not_reject_readable_video(self):
        item, assets, _, _ = self.fixture()
        result = import_spatialvid([item], assets[1:], self.products)[0]
        self.assertTrue(result["is_valid"])
        self.assertEqual(result["spatialvid_info"]["status"], "needs_review")
        self.assertEqual(result["alignment_info"]["status"], "blocked")

    def test_cross_revision_and_duplicates_not_silently_chosen(self):
        item, assets, _, _ = self.fixture()
        other = {**assets[0], "source_metadata": {**assets[0]["source_metadata"], "source_version": "other"}}
        for candidates in (assets+[assets[0]], [other]+assets[1:]):
            result = import_spatialvid([item], candidates, self.products)[0]
            self.assertEqual(result["spatialvid_info"]["status"], "needs_review")

    def test_out_of_range_index_blocks_sidecar(self):
        item, assets, _, _ = self.fixture(indexes="a 0\nb 6\nc 999\n")
        result = import_spatialvid([item], assets, self.products)[0]
        self.assertEqual(result["spatialvid_info"]["reason"], "spatialvid_index_outside_decoded_video")

    def test_source_hash_mismatch_not_imported(self):
        item, assets, folder, _ = self.fixture()
        (folder/"caption.json").write_text('{"changed": true}')
        result = import_spatialvid([item], assets, self.products)[0]
        self.assertEqual(result["spatialvid_info"]["reason"], "spatialvid_sidecar_hash_mismatch")

    def test_zero_quaternion_not_imported(self):
        item, assets, folder, _ = self.fixture()
        poses = np.load(folder/"poses.npy")
        poses[1, 3:] = 0
        np.save(folder/"poses.npy", poses)
        next(a for a in assets if a["role"] == "pose")["sha256"] = sha256(folder/"poses.npy")
        result = import_spatialvid([item], assets, self.products)[0]
        self.assertEqual(result["spatialvid_info"]["reason"], "spatialvid_pose_quaternion_not_unit")

    def test_intrinsics_nonfinite_not_imported(self):
        item, assets, folder, _ = self.fixture()
        intrinsics = np.load(folder/"intrinsics.npy")
        intrinsics[1, 0] = np.nan
        np.save(folder/"intrinsics.npy", intrinsics)
        next(a for a in assets if a["role"] == "intrinsics")["sha256"] = sha256(folder/"intrinsics.npy")
        result = import_spatialvid([item], assets, self.products)[0]
        self.assertEqual(result["spatialvid_info"]["reason"], "spatialvid_pose_or_intrinsics_nonfinite")

    def test_legacy_matrix_pose_not_assumed_w2c(self):
        item, assets, folder, _ = self.fixture()
        np.save(folder/"poses.npy", np.zeros((3, 3, 4), dtype=np.float32))
        next(a for a in assets if a["role"] == "pose")["sha256"] = sha256(folder/"poses.npy")
        result = import_spatialvid([item], assets, self.products)[0]
        self.assertEqual(result["spatialvid_info"]["reason"], "spatialvid_pose_requires_current_n7_w2c_contract")

    def test_repeat_import_is_write_once(self):
        item, assets, _, destination = self.fixture()
        first = import_spatialvid([item], assets, self.products)[0]
        before = {p.relative_to(destination).as_posix(): sha256(p) for p in destination.rglob("*") if p.is_file()}
        second = import_spatialvid([item], assets, self.products)[0]
        after = {p.relative_to(destination).as_posix(): sha256(p) for p in destination.rglob("*") if p.is_file()}
        self.assertEqual(first["spatialvid_info"], second["spatialvid_info"])
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
