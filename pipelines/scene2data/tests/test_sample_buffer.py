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
        self.assertEqual(counts, SampleCounts(1, 1, 1))
        self.assertEqual(np.load(self.root / "rgb.npy").shape, (1, 4, 5, 3))
        self.assertEqual(np.load(self.root / "depth.npy").dtype, np.uint16)
        self.assertEqual(np.load(self.root / "state.npy").shape, (1, 12))
        self.assertEqual(np.load(self.root / "quat.npy").shape, (1, 4))
        self.assertEqual(np.load(self.root / "timestamps.npy").shape, (1,))
        self.assertFalse((self.root / "targets.csv").exists())
        self.assertEqual(buffer.frame_count, 0)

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
        state = np.load(self.root / "state.npy")
        np.testing.assert_allclose(state[:, 6], 1.0, atol=1e-5)
        np.testing.assert_allclose(state[:, 9], 0.0, atol=1e-5)

    def test_finalize_writes_expert(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        buffer.append_frame(
            None,
            np.full((4, 5), 5000, dtype=np.uint16),
            100.0,
            state=(1, 2, 3, 0.1, 0.2, 0.3, 0, 0, 0, 0, 0, 0),
            quat=(1, 0, 0, 0),
        )
        buffer.append_expert(
            np.zeros((1, 8, 3), dtype=np.float32),
            np.asarray([100.0]),
            np.asarray([100.0]),
            np.asarray([2.0], dtype=np.float32),
            np.asarray([True]),
            np.asarray([0.0], dtype=np.float32),
        )
        buffer.finalize(self.root)
        with np.load(self.root / "expert.npz") as expert:
            self.assertEqual(expert["ctrl_pts_world"].shape, (1, 8, 3))
            self.assertEqual(expert["replan_time"].shape, (1,))
            self.assertTrue(bool(expert["valid"][0]))

    def test_finalize_writes_empty_expert(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        buffer.append_frame(
            None, np.zeros((4, 5), dtype=np.uint16), 1.0,
            state=(0,) * 12, quat=(1, 0, 0, 0))
        buffer.finalize(self.root)
        with np.load(self.root / "expert.npz") as expert:
            self.assertEqual(expert["ctrl_pts_world"].shape, (0, 8, 3))
            self.assertEqual(expert["valid"].shape, (0,))

    def test_normalizes_quaternion(self):
        buffer = SampleBuffer(record_color=False, record_depth=True)
        buffer.append_frame(
            None, np.zeros((4, 5), dtype=np.uint16), 1.0,
            state=(0,) * 12, quat=(2.0, 0.0, 0.0, 0.0))
        buffer.finalize(self.root)
        quat = np.load(self.root / "quat.npy")
        self.assertAlmostEqual(float(np.linalg.norm(quat[0])), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
