import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

import sample_summary  # noqa: E402
from sample_summary import shell_exports, summarize_sample  # noqa: E402


def write_trajectory_sample(root, frames=3):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "depth.npy", np.zeros((frames, 4, 5), dtype=np.uint16))
    np.savez(
        root / "trajectory.npz",
        p=np.zeros((frames, 3), dtype=np.float32),
        v=np.zeros((frames, 3), dtype=np.float32),
        a=np.zeros((frames, 3), dtype=np.float32),
        j=np.zeros((frames, 3), dtype=np.float32),
        q=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                  (frames, 1)),
    )
    np.save(root / "timestamps.npy",
            np.arange(frames, dtype=np.float64) / 30.0)
    (root / "goal.json").write_text(json.dumps({
        "frame": "world", "position": [0, 0, 0],
        "orientation": [1, 0, 0, 0]}))
    (root / "meta.json").write_text(json.dumps({
        "camera": {
            "frame_id": "camera", "width": 5, "height": 4,
            "K": [1, 0, 2, 0, 1, 2, 0, 0, 1], "D": [0] * 5,
            "R": np.eye(3).reshape(-1).tolist(),
            "P": [1, 0, 2, 0, 0, 1, 2, 0, 0, 0, 1, 0],
            "pitch_deg": 0.0, "pitch_source": "identity_extrinsics"},
        "depth_scale_m": 0.001, "timestamps_unit": "seconds",
        "fps": 30.0 if frames > 1 else None,
        "state_frame": "world", "orientation_order": "wxyz"}))
    return root


def rewrite_json(path, **changes):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    payload.update(changes)
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


def rewrite_camera(root, **changes):
    path = Path(root) / "meta.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["camera"].update(changes)
    path.write_text(json.dumps(payload), encoding="utf-8")


class SampleSummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_summarizes_trajectory_sample(self):
        summary = summarize_sample(write_trajectory_sample(self.root))
        self.assertTrue(summary["valid"], summary["errors"])
        self.assertEqual(summary["frames"], 3)
        self.assertEqual(summary["depth_frames"], 3)
        self.assertEqual(summary["rgb_frames"], 0)
        self.assertEqual(summary["height"], 4)
        self.assertEqual(summary["width"], 5)

    def test_valid_without_record(self):
        write_trajectory_sample(self.root)
        self.assertFalse((self.root / "record.json").exists())
        self.assertTrue(summarize_sample(self.root)["valid"])

    def test_reports_missing_trajectory(self):
        write_trajectory_sample(self.root)
        (self.root / "trajectory.npz").unlink()
        summary = summarize_sample(self.root)
        self.assertIn("missing trajectory.npz", summary["errors"])

    def test_reports_missing_depth(self):
        write_trajectory_sample(self.root)
        (self.root / "depth.npy").unlink()
        summary = summarize_sample(self.root)
        self.assertIn("missing depth.npy", summary["errors"])

    def test_reports_missing_goal(self):
        write_trajectory_sample(self.root)
        (self.root / "goal.json").unlink()
        summary = summarize_sample(self.root)
        self.assertIn("missing goal.json", summary["errors"])

    def test_reports_missing_meta(self):
        write_trajectory_sample(self.root)
        (self.root / "meta.json").unlink()
        summary = summarize_sample(self.root)
        self.assertIn("missing meta.json", summary["errors"])

    def test_rejects_trajectory_frame_count_mismatch(self):
        write_trajectory_sample(self.root, frames=3)
        np.save(self.root / "depth.npy", np.zeros((2, 4, 5), dtype=np.uint16))
        summary = summarize_sample(self.root)
        self.assertIn("depth frame count 2 != 3", summary["errors"])

    def test_rejects_trajectory_field_row_mismatch(self):
        write_trajectory_sample(self.root)
        with np.load(self.root / "trajectory.npz") as data:
            arrays = {key: data[key] for key in data.files}
        arrays["v"] = arrays["v"][:2]
        np.savez(self.root / "trajectory.npz", **arrays)
        summary = summarize_sample(self.root)
        self.assertIn("trajectory v frame count 2 != 3",
                      " ".join(summary["errors"]))

    def test_rejects_trajectory_dtype(self):
        write_trajectory_sample(self.root)
        with np.load(self.root / "trajectory.npz") as data:
            arrays = {key: data[key] for key in data.files}
        arrays["p"] = arrays["p"].astype(np.float64)
        np.savez(self.root / "trajectory.npz", **arrays)
        summary = summarize_sample(self.root)
        self.assertIn("trajectory p dtype must be float32",
                      " ".join(summary["errors"]))

    def test_rejects_trajectory_extra_field(self):
        write_trajectory_sample(self.root)
        with np.load(self.root / "trajectory.npz") as data:
            arrays = {key: data[key] for key in data.files}
        arrays["extra"] = np.zeros((3, 3), dtype=np.float32)
        np.savez(self.root / "trajectory.npz", **arrays)
        summary = summarize_sample(self.root)
        self.assertIn("trajectory.npz fields", " ".join(summary["errors"]))

    def test_rejects_corrupt_trajectory(self):
        write_trajectory_sample(self.root)
        (self.root / "trajectory.npz").write_text("not a zip")
        summary = summarize_sample(self.root)
        self.assertIn("invalid trajectory.npz", " ".join(summary["errors"]))

    def test_rejects_non_increasing_timestamps(self):
        write_trajectory_sample(self.root)
        np.save(self.root / "timestamps.npy", np.array([0.0, 2.0, 1.0]))
        summary = summarize_sample(self.root)
        self.assertIn("timestamps must be strictly increasing",
                      " ".join(summary["errors"]))

    def test_rejects_timestamps_dtype(self):
        write_trajectory_sample(self.root)
        np.save(self.root / "timestamps.npy",
                np.arange(3, dtype=np.float32) / 30.0)
        summary = summarize_sample(self.root)
        self.assertIn("timestamps.npy must be [N] float64",
                      " ".join(summary["errors"]))

    def test_rejects_zero_quaternion(self):
        write_trajectory_sample(self.root)
        with np.load(self.root / "trajectory.npz") as data:
            arrays = {key: data[key] for key in data.files}
        arrays["q"] = np.zeros_like(arrays["q"])
        np.savez(self.root / "trajectory.npz", **arrays)
        summary = summarize_sample(self.root)
        self.assertIn("quat must be non-zero", " ".join(summary["errors"]))

    def test_rejects_non_unit_quaternion(self):
        write_trajectory_sample(self.root)
        with np.load(self.root / "trajectory.npz") as data:
            arrays = {key: data[key] for key in data.files}
        arrays["q"] = arrays["q"] * 2.0
        np.savez(self.root / "trajectory.npz", **arrays)
        summary = summarize_sample(self.root)
        self.assertIn("quat must be unit norm", " ".join(summary["errors"]))

    def test_rejects_depth_dtype(self):
        write_trajectory_sample(self.root)
        np.save(self.root / "depth.npy",
                np.zeros((3, 4, 5), dtype=np.float32))
        summary = summarize_sample(self.root)
        self.assertIn("depth.npy dtype must be uint16",
                      " ".join(summary["errors"]))

    def test_rejects_rgb_row_mismatch(self):
        write_trajectory_sample(self.root)
        np.save(self.root / "rgb.npy",
                np.zeros((2, 4, 5, 3), dtype=np.uint8))
        summary = summarize_sample(self.root)
        self.assertIn("rgb frame count 2 != 3",
                      " ".join(summary["errors"]))

    def test_rejects_rgb_depth_size_mismatch(self):
        write_trajectory_sample(self.root)
        np.save(self.root / "rgb.npy",
                np.zeros((3, 4, 6, 3), dtype=np.uint8))
        summary = summarize_sample(self.root)
        self.assertIn("rgb and depth sizes differ",
                      " ".join(summary["errors"]))

    def test_accepts_matching_rgb(self):
        write_trajectory_sample(self.root)
        np.save(self.root / "rgb.npy",
                np.zeros((3, 4, 5, 3), dtype=np.uint8))
        summary = summarize_sample(self.root)
        self.assertTrue(summary["valid"], summary["errors"])
        self.assertEqual(summary["rgb_frames"], 3)

    def test_rejects_goal_zero_quaternion(self):
        write_trajectory_sample(self.root)
        rewrite_json(self.root / "goal.json",
                     orientation=[0, 0, 0, 0])
        summary = summarize_sample(self.root)
        self.assertIn("goal orientation must be a unit quaternion",
                      " ".join(summary["errors"]))

    def test_rejects_goal_non_finite(self):
        write_trajectory_sample(self.root)
        rewrite_json(self.root / "goal.json",
                     position=[math.nan, 0, 0])
        summary = summarize_sample(self.root)
        self.assertIn("goal position must be finite",
                      " ".join(summary["errors"]))

    def test_rejects_goal_wrong_frame(self):
        write_trajectory_sample(self.root)
        rewrite_json(self.root / "goal.json", frame="map")
        summary = summarize_sample(self.root)
        self.assertIn("goal frame must be world", " ".join(summary["errors"]))

    def test_rejects_unknown_meta_field(self):
        write_trajectory_sample(self.root)
        rewrite_json(self.root / "meta.json", scene_id="scene_a")
        summary = summarize_sample(self.root)
        self.assertIn("meta.json fields must be exactly",
                      " ".join(summary["errors"]))

    def test_rejects_wrong_depth_scale(self):
        write_trajectory_sample(self.root)
        rewrite_json(self.root / "meta.json", depth_scale_m=0.01)
        summary = summarize_sample(self.root)
        self.assertIn("depth_scale_m", " ".join(summary["errors"]))

    def test_rejects_camera_missing_intrinsics(self):
        write_trajectory_sample(self.root)
        meta = json.loads((self.root / "meta.json").read_text())
        del meta["camera"]["K"]
        (self.root / "meta.json").write_text(json.dumps(meta))
        summary = summarize_sample(self.root)
        self.assertIn("camera K must be 9 finite values",
                      " ".join(summary["errors"]))

    def test_rejects_camera_size_mismatch(self):
        write_trajectory_sample(self.root)
        rewrite_camera(self.root, width=6)
        summary = summarize_sample(self.root)
        self.assertIn("camera size 6x4 != depth 5x4",
                      " ".join(summary["errors"]))

    def test_rejects_camera_empty_frame_id(self):
        write_trajectory_sample(self.root)
        rewrite_camera(self.root, frame_id="")
        summary = summarize_sample(self.root)
        self.assertIn("camera frame_id", " ".join(summary["errors"]))

    def test_rejects_fps_mismatch(self):
        write_trajectory_sample(self.root)
        rewrite_json(self.root / "meta.json", fps=25.0)
        summary = summarize_sample(self.root)
        self.assertIn("meta fps", " ".join(summary["errors"]))

    def test_rejects_single_frame_with_fps(self):
        write_trajectory_sample(self.root, frames=1)
        rewrite_json(self.root / "meta.json", fps=30.0)
        summary = summarize_sample(self.root)
        self.assertIn("meta fps must be null", " ".join(summary["errors"]))

    def test_rejects_bad_meta_json(self):
        write_trajectory_sample(self.root)
        (self.root / "meta.json").write_text("{oops")
        summary = summarize_sample(self.root)
        self.assertIn("invalid meta.json", " ".join(summary["errors"]))

    def test_shell_exports_only_values(self):
        write_trajectory_sample(self.root, frames=2)
        summary = summarize_sample(self.root)
        text = shell_exports(summary)
        self.assertIn("FRAMES=2", text)
        self.assertIn("RGB_FRAMES=0", text)
        self.assertIn("DEPTH_FRAMES=2", text)
        self.assertIn("HEIGHT=4", text)
        self.assertIn("WIDTH=5", text)
        self.assertIn("SAMPLE_VALID=1", text)
        self.assertNotIn("errors", text)

    def test_cli_shell_mode(self):
        write_trajectory_sample(self.root, frames=2)
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools/data_collection/sample_summary.py"),
             "--shell", str(self.root)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("FRAMES=2", result.stdout)
        self.assertIn("SAMPLE_VALID=1", result.stdout)


if __name__ == "__main__":
    unittest.main()
