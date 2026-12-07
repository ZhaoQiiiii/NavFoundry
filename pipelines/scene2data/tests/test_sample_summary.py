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


def write_sample(root, frames=2, color=True, depth=True):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "state.npy", np.zeros((frames, 12), dtype=np.float32))
    np.save(root / "quat.npy",
            np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (frames, 1)))
    np.save(root / "timestamps.npy",
            np.arange(frames, dtype=np.float64) / 30.0)
    if color:
        np.save(root / "rgb.npy",
                np.zeros((frames, 4, 5, 3), dtype=np.uint8))
    if depth:
        np.save(root / "depth.npy",
                np.full((frames, 4, 5), 5000, dtype=np.uint16))


class SampleSummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_summarizes_npy_sample(self):
        write_sample(self.root, frames=2, color=True, depth=True)
        summary = summarize_sample(self.root)
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["rgb_frames"], 2)
        self.assertEqual(summary["depth_frames"], 2)
        self.assertEqual(summary["height"], 4)
        self.assertEqual(summary["width"], 5)

    def test_reports_missing_state(self):
        summary = summarize_sample(self.root)
        self.assertFalse(summary["valid"])
        self.assertIn("missing state.npy", summary["errors"])

    def test_rejects_frame_count_mismatch(self):
        write_sample(self.root, frames=2, color=True, depth=True)
        np.save(self.root / "depth.npy", np.zeros((1, 4, 5), np.uint16))
        summary = summarize_sample(self.root)
        self.assertFalse(summary["valid"])
        self.assertIn("depth frame count", "\n".join(summary["errors"]))

    def test_rejects_missing_image_modality(self):
        write_sample(self.root, frames=2, color=False, depth=False)
        summary = summarize_sample(self.root)
        self.assertFalse(summary["valid"])
        self.assertIn("image modality", "\n".join(summary["errors"]))

    def test_rejects_non_increasing_timestamps(self):
        write_sample(self.root, frames=2)
        np.save(self.root / "timestamps.npy",
                np.asarray([0.0, 0.0], dtype=np.float64))
        summary = summarize_sample(self.root)
        self.assertFalse(summary["valid"])
        self.assertIn("timestamp", "\n".join(summary["errors"]))

    def test_shell_exports_only_values(self):
        write_sample(self.root, frames=2)
        summary = summarize_sample(self.root)
        text = shell_exports(summary)
        self.assertIn("FRAMES=2", text)
        self.assertIn("RGB_FRAMES=2", text)
        self.assertIn("DEPTH_FRAMES=2", text)
        self.assertIn("HEIGHT=4", text)
        self.assertIn("WIDTH=5", text)
        self.assertIn("SAMPLE_VALID=1", text)
        self.assertNotIn("errors", text)

    def test_cli_shell_mode(self):
        write_sample(self.root, frames=2)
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
