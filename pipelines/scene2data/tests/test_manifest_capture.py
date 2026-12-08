import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "batch_collection"))

import manifest  # noqa: E402
try:
    from tests.test_sample_summary import write_trajectory_sample  # noqa: E402
except ImportError:  # discover -s tests imports top-level modules
    from test_sample_summary import write_trajectory_sample  # noqa: E402


def write_published_sample(root, frames=3, status="ok", **record_overrides):
    root = write_trajectory_sample(root, frames)
    record = {
        "schema": "zero-foundry/sample-v1",
        "status": status,
        "frames": frames,
        "rgb_frames": 0,
        "depth_frames": frames,
        "record_color": 0,
        "record_depth": 1,
        "exit_code": 0,
    }
    record.update(record_overrides)
    (root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return root


class CaptureManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_published_record_is_accepted(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        errors, samples = manifest.validate_group(group, 1)
        self.assertEqual(errors, [])
        self.assertEqual(len(samples), 1)

    def test_missing_record_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        (group / "1" / "record.json").unlink()
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("sample count 0 != expected 1", "\n".join(errors))

    def test_failed_record_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2, status="failed")
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("status 'failed'", "\n".join(errors))

    def test_unknown_schema_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2,
                               schema="other/sample-v0")
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("schema", "\n".join(errors))

    def test_invalid_record_json_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        (group / "1" / "record.json").write_text("{oops")
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("invalid record.json", "\n".join(errors))

    def test_non_object_record_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        (group / "1" / "record.json").write_text("[]")
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("record.json must be an object", "\n".join(errors))

    def test_record_frame_count_mismatch_is_rejected(self):
        group = self.root / "group"
        sample = write_published_sample(group / "1", frames=2)
        record_path = sample / "record.json"
        record = json.loads(record_path.read_text())
        record["frames"] = 3
        record_path.write_text(json.dumps(record))
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("record frame count mismatch", "\n".join(errors))

    def test_missing_depth_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        (group / "1" / "depth.npy").unlink()
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("missing depth.npy", "\n".join(errors))

    def test_missing_goal_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        (group / "1" / "goal.json").unlink()
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("missing goal.json", "\n".join(errors))

    def test_missing_meta_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        (group / "1" / "meta.json").unlink()
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("missing meta.json", "\n".join(errors))

    def test_trajectory_row_mismatch_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=3)
        with np.load(group / "1" / "trajectory.npz") as data:
            arrays = {key: data[key] for key in data.files}
        arrays["v"] = arrays["v"][:2]
        np.savez(group / "1" / "trajectory.npz", **arrays)
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("trajectory v frame count 2 != 3", "\n".join(errors))

    def test_trajectory_dtype_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        with np.load(group / "1" / "trajectory.npz") as data:
            arrays = {key: data[key] for key in data.files}
        arrays["p"] = arrays["p"].astype(np.float64)
        np.savez(group / "1" / "trajectory.npz", **arrays)
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("trajectory p dtype must be float32", "\n".join(errors))

    def test_zero_goal_quaternion_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        goal_path = group / "1" / "goal.json"
        goal = json.loads(goal_path.read_text())
        goal["orientation"] = [0, 0, 0, 0]
        goal_path.write_text(json.dumps(goal))
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("goal orientation must be a unit quaternion",
                      "\n".join(errors))

    def test_camera_missing_intrinsics_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        meta_path = group / "1" / "meta.json"
        meta = json.loads(meta_path.read_text())
        del meta["camera"]["K"]
        meta_path.write_text(json.dumps(meta))
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("camera K must be 9 finite values", "\n".join(errors))

    def test_camera_size_mismatch_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        meta_path = group / "1" / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["camera"]["width"] = 6
        meta_path.write_text(json.dumps(meta))
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("camera size 6x4 != depth 5x4", "\n".join(errors))

    def test_record_depth_disabled_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2, record_depth=0)
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("record_depth", "\n".join(errors))

    def test_enabled_color_missing_rgb_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2,
                               record_color=1, rgb_frames=2)
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("missing rgb.npy for enabled color", "\n".join(errors))

    def test_expected_sample_count_mismatch_is_rejected(self):
        group = self.root / "group"
        write_published_sample(group / "1", frames=2)
        errors, _ = manifest.validate_group(group, 2)
        self.assertIn("sample count 1 != expected 2", "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
