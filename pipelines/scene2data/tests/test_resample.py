import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from resample import resample_sample  # noqa: E402


def motion_fixture(timestamps):
    timestamps = np.asarray(timestamps, dtype=np.float64)
    positions = np.column_stack(
        [timestamps, 2.0 * timestamps, np.zeros_like(timestamps)])
    velocities = np.column_stack(
        [np.ones_like(timestamps), np.zeros_like(timestamps),
         np.zeros_like(timestamps)])
    quaternions = np.tile(
        np.array([1.0, 0.0, 0.0, 0.0]), (len(timestamps), 1))
    return positions, velocities, quaternions


class ResampleTests(unittest.TestCase):
    def test_closes_jitter_to_uniform_grid(self):
        timestamps = np.array([0.0, 0.001, 0.031, 0.151, 0.181])
        positions, velocities, quaternions = motion_fixture(timestamps)
        result = resample_sample(timestamps, positions, velocities,
                                 quaternions, fps=30)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(np.diff(result.timestamps), 1 / 30,
                                   atol=1e-9)
        self.assertEqual(float(result.timestamps[0]), 0.0)
        np.testing.assert_array_equal(
            result.frame_indices, [0, 2, 2, 3, 3, 4])
        np.testing.assert_allclose(result.positions[:, 0],
                                   result.timestamps, atol=1e-12)
        np.testing.assert_allclose(result.positions[:, 1],
                                   2.0 * result.timestamps, atol=1e-12)

    def test_uniform_input_is_preserved(self):
        timestamps = np.arange(4, dtype=np.float64) / 30.0
        positions, velocities, quaternions = motion_fixture(timestamps)
        result = resample_sample(timestamps, positions, velocities,
                                 quaternions, fps=30)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result.frame_indices, [0, 1, 2, 3])
        np.testing.assert_allclose(result.positions, positions, atol=1e-12)
        np.testing.assert_allclose(result.velocities, velocities, atol=1e-12)
        np.testing.assert_allclose(result.quaternions, quaternions, atol=1e-12)

    def test_slerp_uses_shortest_path(self):
        timestamps = np.array([0.0, 1.0])
        positions = np.zeros((2, 3))
        velocities = np.zeros((2, 3))
        half = np.sqrt(0.5)
        quaternions = np.array([[1.0, 0.0, 0.0, 0.0],
                                [-half, 0.0, 0.0, -half]])
        result = resample_sample(timestamps, positions, velocities,
                                 quaternions, fps=2, max_gap_s=2.0)
        expected = np.array([np.cos(np.pi / 8), 0.0, 0.0,
                             np.sin(np.pi / 8)])
        np.testing.assert_allclose(result.quaternions[1], expected, atol=1e-7)
        np.testing.assert_allclose(
            np.linalg.norm(result.quaternions, axis=1), 1.0, atol=1e-12)

    def test_nearest_frame_prefers_earlier_on_tie(self):
        timestamps = np.array([0.0, 0.2])
        positions, velocities, quaternions = motion_fixture(timestamps)
        result = resample_sample(timestamps, positions, velocities,
                                 quaternions, fps=10)
        np.testing.assert_array_equal(result.frame_indices, [0, 0, 1])

    def test_epoch_scale_timestamps_stay_strictly_increasing(self):
        timestamps = 1_700_000_000.0 + np.array([0.0, 0.001, 0.031, 0.151])
        positions, velocities, quaternions = motion_fixture(timestamps)
        result = resample_sample(timestamps, positions, velocities,
                                 quaternions, fps=30)
        self.assertIsNotNone(result)
        self.assertTrue(bool(np.all(np.diff(result.timestamps) > 0)))
        np.testing.assert_allclose(np.diff(result.timestamps), 1 / 30,
                                   atol=1e-6)

    def test_skips_when_gap_exceeds_limit(self):
        timestamps = np.array([0.0, 0.6])
        positions, velocities, quaternions = motion_fixture(timestamps)
        self.assertIsNone(resample_sample(
            timestamps, positions, velocities, quaternions, fps=30,
            max_gap_s=0.5))

    def test_skips_when_span_has_no_full_period(self):
        timestamps = np.array([0.0, 0.01])
        positions, velocities, quaternions = motion_fixture(timestamps)
        self.assertIsNone(resample_sample(
            timestamps, positions, velocities, quaternions, fps=30))

    def test_skips_single_frame(self):
        timestamps = np.array([1.0])
        positions, velocities, quaternions = motion_fixture(timestamps)
        self.assertIsNone(resample_sample(
            timestamps, positions, velocities, quaternions, fps=30))

    def test_rejects_non_increasing_timestamps(self):
        timestamps = np.array([1.0, 1.0])
        positions, velocities, quaternions = motion_fixture(timestamps)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            resample_sample(timestamps, positions, velocities,
                            quaternions, fps=30)

    def test_rejects_invalid_fps(self):
        timestamps = np.array([0.0, 0.1])
        positions, velocities, quaternions = motion_fixture(timestamps)
        with self.assertRaises(ValueError):
            resample_sample(timestamps, positions, velocities,
                            quaternions, fps=0)


if __name__ == "__main__":
    unittest.main()
