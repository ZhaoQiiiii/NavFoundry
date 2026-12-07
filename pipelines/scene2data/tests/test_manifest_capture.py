import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "batch_collection"))

import manifest  # noqa: E402


def write_npy_sample(record, *, frames=2, color=False, depth=True,
                     record_color=None, record_depth=None,
                     wam_closed=None):
    record.mkdir(parents=True)
    np.save(record / "state.npy",
            np.zeros((frames, 12), dtype=np.float32))
    np.save(record / "quat.npy",
            np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (frames, 1)))
    np.save(record / "timestamps.npy",
            np.arange(frames, dtype=np.float64) / 30.0)
    if color:
        np.save(record / "rgb.npy",
                np.zeros((frames, 4, 5, 3), dtype=np.uint8))
    if depth:
        np.save(record / "depth.npy",
                np.full((frames, 4, 5), 5000, dtype=np.uint16))
    (record / "meta.json").write_text(
        json.dumps({"scene_id": "scene_a"}), encoding="utf-8")
    if record_color is None:
        record_color = color
    if record_depth is None:
        record_depth = depth
    saver = {
        "status": "ok",
        "frames": frames,
        "rgb_frames": frames if color else 0,
        "depth_frames": frames if depth else 0,
        "record_color": 1 if record_color else 0,
        "record_depth": 1 if record_depth else 0,
        "wam_recording": 1 if wam_closed is not None else 0,
    }
    if wam_closed is not None:
        (record / "recording.json").write_text(
            json.dumps({"closed": wam_closed}), encoding="utf-8")
    (record / "saver_result.json").write_text(
        json.dumps(saver), encoding="utf-8")


class CaptureManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_npy_sample_is_accepted(self):
        group = self.root / "group"
        write_npy_sample(group / "1", frames=2, color=False, depth=True)
        errors, samples = manifest.validate_group(group, 1)
        self.assertEqual(errors, [])
        self.assertEqual(len(samples), 1)

    def test_state_npy_is_required_for_new_sample(self):
        group = self.root / "group"
        write_npy_sample(group / "1", frames=2, color=False, depth=True)
        (group / "1" / "state.npy").unlink()
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("state.npy", "\n".join(errors))

    def test_enabled_depth_missing_is_rejected_even_with_zero_counts(self):
        group = self.root / "group"
        write_npy_sample(
            group / "1", frames=2, color=False, depth=False,
            record_depth=True)
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("depth.npy", "\n".join(errors))

    def test_no_capture_modality_is_rejected(self):
        group = self.root / "group"
        write_npy_sample(
            group / "1", frames=2, color=False, depth=False,
            record_color=False, record_depth=False)
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("no capture modality", "\n".join(errors))

    def test_unclosed_wam_recording_is_rejected(self):
        group = self.root / "group"
        write_npy_sample(
            group / "1", frames=2, color=False, depth=True,
            wam_closed=False)
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("WAM recording is not closed", "\n".join(errors))

    def test_null_saver_counters_are_rejected_without_crashing(self):
        group = self.root / "group"
        write_npy_sample(group / "1", frames=2, color=False, depth=True)
        path = group / "1" / "saver_result.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["frames"] = None
        payload["depth_frames"] = "many"
        path.write_text(json.dumps(payload), encoding="utf-8")
        errors, _ = manifest.validate_group(group, 1)
        self.assertIn("saver frame count mismatch", "\n".join(errors))
        self.assertIn("saver depth count mismatch", "\n".join(errors))

    def test_closed_wam_recording_is_accepted(self):
        group = self.root / "group"
        write_npy_sample(
            group / "1", frames=2, color=False, depth=True,
            wam_closed=True)
        errors, _ = manifest.validate_group(group, 1)
        self.assertEqual(errors, [])

    def test_extra_candidate_missing_state_is_rejected(self):
        group = self.root / "group"
        write_npy_sample(group / "1", frames=2, color=False, depth=True)
        (group / "2").mkdir()
        (group / "2" / "meta.json").write_text("{}", encoding="utf-8")
        errors, _ = manifest.validate_group(group, 2)
        self.assertIn("state.npy", "\n".join(errors))
        self.assertIn("saver_result.json", "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
