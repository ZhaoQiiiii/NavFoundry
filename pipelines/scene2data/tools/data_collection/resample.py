"""Uniform-time resampling for finalized scene2data samples."""

from typing import NamedTuple

import numpy as np

MAX_INTERPOLATION_GAP_S = 0.5


class ResampledSample(NamedTuple):
    timestamps: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    quaternions: np.ndarray
    frame_indices: np.ndarray


def resample_sample(timestamps, positions, velocities, quaternions, fps,
                    max_gap_s=MAX_INTERPOLATION_GAP_S):
    """Resample a sample onto a fixed-rate grid.

    Returns ``None`` when the source cannot be resampled safely: fewer than
    two frames, a gap longer than ``max_gap_s``, or a span shorter than one
    frame period. Invalid arguments raise ``ValueError``.
    """
    timestamps = np.asarray(timestamps, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    velocities = np.asarray(velocities, dtype=np.float64)
    quaternions = np.asarray(quaternions, dtype=np.float64)

    if not np.isfinite(fps) or float(fps) <= 0.0:
        raise ValueError("fps must be a positive finite number")
    if timestamps.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    count = int(timestamps.shape[0])
    if positions.shape != (count, 3):
        raise ValueError("positions must be [N, 3]")
    if velocities.shape != (count, 3):
        raise ValueError("velocities must be [N, 3]")
    if quaternions.shape != (count, 4):
        raise ValueError("quaternions must be [N, 4]")
    if count > 1 and not bool(np.all(np.diff(timestamps) > 0)):
        raise ValueError("timestamps must be strictly increasing")

    if count < 2:
        return None
    intervals = np.diff(timestamps)
    if float(np.max(intervals)) > float(max_gap_s):
        return None

    span = float(timestamps[-1] - timestamps[0])
    frames = int(np.floor(span * float(fps) + 1e-6)) + 1
    if frames < 2:
        return None

    grid = timestamps[0] + np.arange(frames, dtype=np.float64) / float(fps)
    positions_out = np.column_stack([
        np.interp(grid, timestamps, positions[:, axis]) for axis in range(3)
    ])
    velocities_out = np.column_stack([
        np.interp(grid, timestamps, velocities[:, axis]) for axis in range(3)
    ])
    quaternions_out = _slerp_sequence(timestamps, quaternions, grid)
    frame_indices = _nearest_indices(timestamps, grid)
    return ResampledSample(
        timestamps=grid,
        positions=positions_out,
        velocities=velocities_out,
        quaternions=quaternions_out,
        frame_indices=frame_indices,
    )


def _slerp_sequence(timestamps, quaternions, grid):
    quats = np.array(quaternions, dtype=np.float64, copy=True)
    norms = np.linalg.norm(quats, axis=1)
    if not bool(np.all(norms > 0.0)):
        raise ValueError("quaternions must be non-zero")
    quats /= norms[:, None]
    for index in range(1, len(quats)):
        if float(np.dot(quats[index - 1], quats[index])) < 0.0:
            quats[index] = -quats[index]

    right = np.searchsorted(timestamps, grid, side="right") - 1
    right = np.clip(right, 0, len(timestamps) - 2)
    fractions = (grid - timestamps[right]) / (
        timestamps[right + 1] - timestamps[right])
    fractions = np.clip(fractions, 0.0, 1.0)
    output = np.empty((len(grid), 4), dtype=np.float64)
    for index, fraction in enumerate(fractions):
        output[index] = _slerp(
            quats[right[index]], quats[right[index] + 1], float(fraction))
    return output


def _slerp(first, second, fraction):
    dot = float(np.dot(first, second))
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        result = (1.0 - fraction) * first + fraction * second
        return result / np.linalg.norm(result)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    first_weight = np.sin((1.0 - fraction) * theta) / sin_theta
    second_weight = np.sin(fraction * theta) / sin_theta
    return first_weight * first + second_weight * second


def _nearest_indices(timestamps, grid):
    right = np.searchsorted(timestamps, grid, side="left")
    right = np.clip(right, 0, len(timestamps) - 1)
    left = np.clip(right - 1, 0, len(timestamps) - 1)
    left_distance = np.abs(grid - timestamps[left])
    right_distance = np.abs(grid - timestamps[right])
    return np.where(
        left_distance <= right_distance, left, right).astype(np.int64)
