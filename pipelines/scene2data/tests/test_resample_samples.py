import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from resample_samples import resample_sample_dir  # noqa: E402
from sample_buffer import SampleBuffer  # noqa: E402
from sample_summary import summarize_sample  # noqa: E402


def write_sample(root, timestamps, status="ok"):
    buffer = SampleBuffer(record_color=False, record_depth=True)
    for index, timestamp in enumerate(timestamps):
        buffer.append_frame(
            None, np.full((2, 3), index + 1, dtype=np.uint16), timestamp,
            state=(float(index), 0.0, 0.0, 1.0, 0.0, 0.0,
                   0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            quat=(1.0, 0.0, 0.0, 0.0))
    counts = buffer.finalize(root)
    measured = (1.0 / np.median(np.diff(timestamps))
                if len(timestamps) > 1 else None)
    (root / "meta.json").write_text(json.dumps({
        "camera": {
            "frame_id": "camera", "width": 3, "height": 2,
            "K": [1, 0, 1.5, 0, 1, 1, 0, 0, 1], "D": [0] * 5,
            "R": np.eye(3).reshape(-1).tolist(),
            "P": [1, 0, 1.5, 0, 0, 1, 1, 0, 0, 0, 1, 0],
            "pitch_deg": 0.0, "pitch_source": "identity_extrinsics",
            "intrinsics_source": "meta_camera", "body_extrinsics": None},
        "depth_scale_m": 1.0, "depth_invalid_value": "nan",
        "timestamps_unit": "seconds",
        "time_sampling": "uniform" if len(timestamps) > 1 else "source_pts",
        "fps": measured, "state_frame": "world",
        "coordinate_domain": "scene:test",
        "pose_subject": "body", "subject_axes": "unspecified",
        "reference_axes": "unspecified", "orientation_order": "wxyz",
        "orientation_semantics": "reference_from_subject",
        "scale_status": "simulator_metric",
        "ground_truth_fields": ["depth", "p", "v", "q"],
        "state_sources": {
            "p": "simulator_odom", "v": "simulator_odom",
            "q": "simulator_odom", "a": "finite_difference",
            "j": "finite_difference"},
        "world_from_sequence": counts.world_from_sequence},
        sort_keys=True, indent=2) + "\n")
    (root / "record.json").write_text(json.dumps({
        "schema": "zero-foundry/sequence", "status": status,
        "producer": "scene2data", "sequence_id": "g001_t001",
        "coordinate_domain": "scene:test",
        "frames": len(timestamps), "rgb_frames": 0,
        "depth_frames": len(timestamps), "record_color": False,
        "record_depth": True, "exit_code": 0,
        "dataset": "InteriorGS", "scene": "scene",
        "group_id": "1", "target_index": 1,
        "target_type": "point", "v_cmd_mps": 3.0,
        "renderer": "gsplat", "simulator": "perfect_drone",
        "config": {"path": "", "sha256": ""}},
        sort_keys=True, indent=2) + "\n")


def snapshot(root):
    return {path.name: path.read_bytes() for path in root.iterdir()}


class ResampleSamplesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.scene = self.root / "scene"
        self.sample = self.scene / "1" / "1"
        self.sample.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dry_run_reports_without_writing(self):
        write_sample(self.sample, np.array([100.0, 100.001, 100.031, 100.151]))
        before = snapshot(self.sample)
        result = resample_sample_dir(self.sample, fps=30, apply=False)
        self.assertEqual(result["status"], "dry-run")
        self.assertEqual(result["source_frames"], 4)
        self.assertEqual(result["target_frames"], 5)
        self.assertEqual(snapshot(self.sample), before)

    def test_apply_rewrites_and_revalidates(self):
        write_sample(self.sample, np.array([100.0, 100.001, 100.031, 100.151]))
        result = resample_sample_dir(self.sample, fps=30, apply=True)
        self.assertEqual(result["status"], "converted")
        timestamps = np.load(self.sample / "timestamps.npy")
        np.testing.assert_allclose(np.diff(timestamps), 1 / 30, atol=1e-9)
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["frames"], len(timestamps))
        self.assertEqual(record["depth_frames"], len(timestamps))
        meta = json.loads((self.sample / "meta.json").read_text())
        self.assertAlmostEqual(
            meta["fps"], 1.0 / np.median(np.diff(timestamps)), places=9)
        self.assertTrue(summarize_sample(self.sample)["valid"])
        self.assertFalse((self.sample / "record.json.converting").exists())

    def test_apply_refreshes_scene_records(self):
        write_sample(self.sample, np.array([100.0, 100.001, 100.031, 100.151]))
        scene_records = self.scene / "records.json"
        scene_records.write_text(json.dumps({"samples": []}) + "\n")
        resample_sample_dir(self.sample, fps=30, apply=True)
        records = json.loads(scene_records.read_text())
        self.assertEqual(records["published_count"], 1)
        self.assertEqual(records["samples"][0]["frames"], 5)
        self.assertEqual(records["samples"][0]["depth_frames"], 5)

    def test_skips_when_gap_exceeds_limit(self):
        write_sample(self.sample, np.array([0.0, 1.0]))
        before = snapshot(self.sample)
        result = resample_sample_dir(self.sample, fps=30, apply=True)
        self.assertEqual(result["status"], "skipped")
        self.assertEqual(snapshot(self.sample), before)

    def test_skips_non_ok_sample(self):
        write_sample(
            self.sample, np.array([0.0, 0.001, 0.031, 0.151]),
            status="failed")
        before = snapshot(self.sample)
        result = resample_sample_dir(self.sample, fps=30, apply=True)
        self.assertEqual(result["status"], "skipped")
        self.assertEqual(snapshot(self.sample), before)

    def test_failure_leaves_sample_unpublished(self):
        write_sample(self.sample, np.array([0.0, 0.001, 0.031, 0.151]))
        with mock.patch.object(
                SampleBuffer, "finalize", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                resample_sample_dir(self.sample, fps=30, apply=True)
        self.assertFalse((self.sample / "record.json").exists())
        self.assertTrue((self.sample / "record.json.converting").exists())


if __name__ == "__main__":
    unittest.main()
