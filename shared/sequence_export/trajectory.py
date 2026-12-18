"""Shared world-space trajectory payload for review pages."""

import json
import math
from pathlib import Path

import numpy as np

from shared.sequence_reader.coordinates import subject_basis, trajectory_to_world
from shared.sequence_reader.normalize import rotation_from_quaternion

DEFAULT_DISPLAY_POINTS = 512
DEFAULT_VIEW_PITCH = 0.35


def sampled_indices(count, limit=DEFAULT_DISPLAY_POINTS):
    if count <= 0 or limit <= 0:
        return []
    if count <= limit:
        return list(range(count))
    return sorted(set(int(round(value))
                      for value in np.linspace(0, count - 1, limit)))


def trajectory_velocities(positions, timestamps):
    positions = np.asarray(positions, dtype=np.float64)
    count = len(positions)
    if count < 2:
        return np.zeros((count, 3), dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    if times.ndim != 1 or len(times) != count \
            or not np.isfinite(times).all():
        return np.zeros((count, 3), dtype=np.float64)
    deltas = np.diff(times)
    if np.any(deltas <= 0):
        return np.zeros((count, 3), dtype=np.float64)
    steps = np.diff(positions, axis=0) / deltas[:, None]
    velocities = np.zeros((count, 3), dtype=np.float64)
    if count == 2:
        velocities[:] = steps[0]
        return velocities
    velocities[0] = steps[0]
    velocities[-1] = steps[-1]
    velocities[1:-1] = (steps[:-1] + steps[1:]) * 0.5
    return velocities


def trajectory_view(positions, quaternions, basis):
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) \
            or not np.isfinite(points).all():
        raise ValueError("invalid_trajectory_view_positions")
    heading = None
    if quaternions is not None:
        values = np.asarray(quaternions, dtype=np.float64)
        if values.ndim == 2 and values.shape == (len(points), 4) \
                and np.isfinite(values).all():
            rotation = rotation_from_quaternion(values[0])
            heading = rotation @ np.asarray(
                basis["forward"], dtype=np.float64)
    if heading is None:
        heading = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        for index in range(1, len(points)):
            delta = points[index] - points[index - 1]
            if float(np.linalg.norm(delta)) > 1e-12:
                heading = delta
                break
    horizontal = np.asarray([heading[0], heading[1]], dtype=np.float64)
    norm = float(np.linalg.norm(horizontal))
    if not np.isfinite(norm) or norm < 1e-9:
        horizontal = np.asarray([1.0, 0.0], dtype=np.float64)
    else:
        horizontal = horizontal / norm
    yaw = float(math.atan2(-horizontal[1], -horizontal[0]))
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) * 0.5
    span = max(float(np.linalg.norm(maximum - minimum)), 1e-3)
    return {
        "target": [round(float(value), 5) for value in center],
        "yaw": round(yaw, 6),
        "pitch": DEFAULT_VIEW_PITCH,
        "span": round(span, 6),
    }


def build_trajectory_payload(meta, positions, quaternions, timestamps,
                             limit=DEFAULT_DISPLAY_POINTS):
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) \
            or not np.isfinite(points).all():
        raise ValueError("preview_trajectory_invalid")
    world_positions, world_quaternions = trajectory_to_world(
        meta, points, quaternions)
    basis = subject_basis(
        meta.get("pose_subject", "camera"),
        meta.get("subject_axes", "unspecified"))
    indices = sampled_indices(len(world_positions), limit)
    sampled_positions = [
        [round(float(value), 5) for value in world_positions[index]]
        for index in indices
    ]
    velocities = trajectory_velocities(world_positions, timestamps)
    sampled_velocities = [
        [round(float(value), 4) for value in velocities[index]]
        for index in indices
    ]
    sampled_quaternions = None
    if world_quaternions is not None:
        sampled_quaternions = [
            [round(float(value), 6) for value in world_quaternions[index]]
            for index in indices
        ]
    return {
        "positions": sampled_positions,
        "velocities": sampled_velocities,
        "quaternions": sampled_quaternions,
        "subject_basis": basis,
        "view": trajectory_view(
            world_positions, world_quaternions, basis),
    }


def load_trajectory_payload(root, relative_path,
                            limit=DEFAULT_DISPLAY_POINTS):
    folder = Path(root) / relative_path
    try:
        meta = json.loads(
            (folder / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("preview_trajectory_invalid")
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            if "p" not in data.files:
                raise ValueError("preview_trajectory_invalid")
            positions = np.asarray(data["p"], dtype=np.float64)
            quaternions = (
                np.asarray(data["q"], dtype=np.float64)
                if "q" in data.files else None)
        timestamps = np.asarray(
            np.load(folder / "timestamps.npy"), dtype=np.float64)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("preview_trajectory_invalid") from exc
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) \
            or not np.isfinite(positions).all():
        raise ValueError("preview_trajectory_invalid")
    if timestamps.ndim != 1 or len(timestamps) != len(positions) \
            or not np.isfinite(timestamps).all() \
            or (len(timestamps) > 1
                and bool(np.any(np.diff(timestamps) <= 0))):
        raise ValueError("preview_trajectory_invalid")
    if quaternions is not None and (
            quaternions.ndim != 2
            or quaternions.shape != (len(positions), 4)
            or not np.isfinite(quaternions).all()):
        raise ValueError("preview_trajectory_invalid")
    return build_trajectory_payload(
        meta, positions, quaternions, timestamps, limit)
