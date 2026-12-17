import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from sample_buffer import (  # noqa: E402
    SampleBuffer, SampleBufferFull, SampleCounts,
)


class SampleBufferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_finalize_writes_npy(self):
        buffer = SampleBuffer(record_color=True, record_depth=True)
        buffer.append_frame(
            np.zeros((4, 5, 3), dtype=np.uint8),
            np.full((4, 5), 5000, dtype=np.uint16),
            100.0,
            state=(1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            quat=(1.0, 0.0, 0.0, 0.0),
        )
        counts = buffer.finalize(self.root)
        self.assertEqual(
            (counts.frames, counts.rgb_frames, counts.depth_frames),
            (1, 1, 1))
        self.assertEqual(np.load(self.root / "rgb.npy").shape, (1, 4, 5, 3))
        depth = np.load(self.root / "depth.npy")
        self.assertEqual(depth.dtype, np.float32)
        self.assertAlmostEqual(float(depth[0, 0, 0]), 5.0, places=6)
        self.assertEqual(np.load(self.root / "timestamps.npy").shape, (1,))
        with np.load(self.root / "trajectory.npz") as data:
            self.assertEqual(data["p"].shape, (1, 3))
            self.assertEqual(data["p"].dtype, np.float64)
        for legacy in ("state.npy", "quat.npy", "expert.npz"):
            self.assertFalse((self.root / legacy).exists(), legacy)
        self.assertEqual(buffer.frame_count, 0)

    def test_finalize_writes_trajectory_npz(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        buffer.append_frame(
            None, np.full((4, 5), 5000, dtype=np.uint16), 1.0,
            state=(0.0,) * 12, quat=(1.0, 0.0, 0.0, 0.0))
        buffer.finalize(self.root)
        with np.load(self.root / "trajectory.npz") as data:
            self.assertEqual(set(data.files), {"p", "v", "a", "j", "q"})
            self.assertEqual(data["p"].shape, (1, 3))
            self.assertEqual(data["q"].shape, (1, 4))

    def test_finalize_does_not_write_expert(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        buffer.append_frame(
            None, np.full((4, 5), 5000, dtype=np.uint16), 1.0,
            state=(0.0,) * 12, quat=(1.0, 0.0, 0.0, 0.0))
        buffer.finalize(self.root)
        self.assertFalse((self.root / "expert.npz").exists())

    def test_finalize_rejects_non_increasing_timestamps(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        for timestamp in (2.0, 1.0):
            buffer.append_frame(
                None, np.full((4, 5), 5000, dtype=np.uint16), timestamp,
                state=(0.0,) * 12, quat=(1.0, 0.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            buffer.finalize(self.root)

    def test_rejects_frame_shape_change(self):
        buffer = SampleBuffer(record_color=True, record_depth=False)
        buffer.append_frame(np.zeros((4, 5, 3), np.uint8), None, 1.0,
                            state=(0,) * 12, quat=(1, 0, 0, 0))
        with self.assertRaises(ValueError):
            buffer.append_frame(np.zeros((5, 5, 3), np.uint8), None, 2.0,
                                state=(0,) * 12, quat=(1, 0, 0, 0))

    def test_buffer_limit_aborts_without_writing(self):
        buffer = SampleBuffer(record_color=True, record_depth=False, max_bytes=10)
        with self.assertRaises(SampleBufferFull):
            buffer.append_frame(np.zeros((4, 5, 3), np.uint8), None, 1.0,
                                state=(0,) * 12, quat=(1, 0, 0, 0))
        self.assertFalse((self.root / "rgb.npy").exists())

    def test_failed_buffer_never_finalizes(self):
        buffer = SampleBuffer(record_color=True, record_depth=False, max_bytes=10)
        with self.assertRaises(SampleBufferFull):
            buffer.append_frame(np.zeros((4, 5, 3), np.uint8), None, 1.0,
                                state=(0,) * 12, quat=(1, 0, 0, 0))
        buffer.clear()
        with self.assertRaises(RuntimeError):
            buffer.finalize(self.root)

    def test_finalize_fills_acceleration_from_velocity(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        for index, timestamp in enumerate((0.0, 1.0, 2.0)):
            buffer.append_frame(
                None, np.zeros((4, 5), dtype=np.uint16), timestamp,
                state=(0.0, 0.0, 0.0,
                       float(index), 0.0, 0.0,
                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                quat=(1.0, 0.0, 0.0, 0.0),
            )
        buffer.finalize(self.root)
        with np.load(self.root / "trajectory.npz") as data:
            np.testing.assert_allclose(data["a"][:, 0], 1.0, atol=1e-5)
            np.testing.assert_allclose(data["j"][:, 0], 0.0, atol=1e-5)

    def test_normalizes_quaternion(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        buffer.append_frame(
            None, np.zeros((4, 5), dtype=np.uint16), 1.0,
            state=(0,) * 12, quat=(2.0, 0.0, 0.0, 0.0))
        buffer.finalize(self.root)
        with np.load(self.root / "trajectory.npz") as data:
            self.assertAlmostEqual(
                float(np.linalg.norm(data["q"][0])), 1.0, places=6)

    def append_motion(self, buffer, timestamps, depths):
        for index, (timestamp, depth) in enumerate(zip(timestamps, depths)):
            buffer.append_frame(
                None, np.full((1, 1), depth, dtype=np.uint16), timestamp,
                state=(float(index), 0.0, 0.0, 1.0, 0.0, 0.0,
                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                quat=(1.0, 0.0, 0.0, 0.0))

    def test_finalize_resamples_when_fps_given(self):
        buffer = SampleBuffer(record_color=False, record_depth=True, fps=30)
        timestamps = (100.0, 100.001, 100.031, 100.151)
        self.append_motion(buffer, timestamps, (1, 2, 3, 4))
        counts = buffer.finalize(self.root)
        saved = np.load(self.root / "timestamps.npy")
        self.assertEqual(counts.frames, 5)
        np.testing.assert_allclose(np.diff(saved), 1 / 30, atol=1e-9)
        self.assertAlmostEqual(1.0 / np.median(np.diff(saved)), 30.0, places=6)
        np.testing.assert_allclose(
            np.load(self.root / "depth.npy")[:, 0, 0],
            np.asarray([1, 3, 3, 4, 4]) * 0.001, atol=1e-6)
        with np.load(self.root / "trajectory.npz") as data:
            np.testing.assert_allclose(
                data["p"][:, 0],
                np.interp(saved, timestamps, [0, 1, 2, 3]), atol=1e-6)
            self.assertEqual(data["p"].dtype, np.float64)
            self.assertTrue(bool(np.all(np.isfinite(data["a"]))))

    def test_finalize_without_fps_keeps_source_timestamps(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        timestamps = (100.0, 100.001, 100.031, 100.151)
        self.append_motion(buffer, timestamps, (1, 2, 3, 4))
        counts = buffer.finalize(self.root)
        self.assertEqual(counts.frames, 4)
        np.testing.assert_array_equal(
            np.load(self.root / "timestamps.npy"), timestamps)

    def test_finalize_keeps_source_when_gap_exceeds_limit(self):
        buffer = SampleBuffer(record_color=False, record_depth=True, fps=30)
        timestamps = (0.0, 1.0)
        self.append_motion(buffer, timestamps, (1, 2))
        counts = buffer.finalize(self.root)
        self.assertEqual(counts.frames, 2)
        np.testing.assert_array_equal(
            np.load(self.root / "timestamps.npy"), timestamps)

    def test_rgb_resampling_uses_depth_indices(self):
        buffer = SampleBuffer(record_color=True, record_depth=True, fps=30)
        timestamps = (0.0, 0.001, 0.031, 0.151)
        for index, timestamp in enumerate(timestamps):
            buffer.append_frame(
                np.full((1, 1, 3), index, dtype=np.uint8),
                np.full((1, 1), index + 1, dtype=np.uint16),
                timestamp,
                state=(0.0,) * 12, quat=(1.0, 0.0, 0.0, 0.0))
        buffer.finalize(self.root)
        rgb = np.load(self.root / "rgb.npy")[:, 0, 0, 0]
        depth = np.load(self.root / "depth.npy")[:, 0, 0]
        np.testing.assert_array_equal(
            rgb, np.rint(depth * 1000.0).astype(int) - 1)


if __name__ == "__main__":
    unittest.main()
