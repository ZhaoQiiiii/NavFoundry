"""FAST-LIO paired BEV: geometry responsibilities."""

import math
import numpy as np


def parse_axis_spec(value):
    text = str(value).strip().lower()
    axes = {
        "x": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "+x": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "-x": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        "y": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "+y": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "-y": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "z": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "+z": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "-z": np.array([0.0, 0.0, -1.0], dtype=np.float32),
    }
    if text not in axes:
        raise ValueError("Unsupported axis '%s'; use x/y/z with an optional sign." % value)
    return axes[text]


def normalize(vector, fallback):
    vector = np.asarray(vector, dtype=np.float32)
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length <= 1e-6:
        return np.asarray(fallback, dtype=np.float32)
    return (vector / length).astype(np.float32)


def rotate_vector_around_axis(vector, axis, angle_deg):
    angle = math.radians(float(angle_deg))
    vector = np.asarray(vector, dtype=np.float32)
    if abs(angle) <= 1e-12:
        return vector
    axis = normalize(axis, [0.0, 0.0, 1.0])
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    return (
        vector * cos_angle
        + np.cross(axis, vector) * sin_angle
        + axis * np.dot(axis, vector) * (1.0 - cos_angle)
    ).astype(np.float32)


def quaternion_to_rotation(qx, qy, qz, qw):
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def pose_body_axes(pose):
    rotation = pose["rotation"]
    body_forward = parse_axis_spec(pose["body_forward_axis"])
    world_up = parse_axis_spec(pose["world_up_axis"])
    forward = rotation @ body_forward
    forward = forward - np.dot(forward, world_up) * world_up
    forward = normalize(forward, [1.0, 0.0, 0.0])
    up = normalize(world_up, [0.0, 0.0, 1.0])
    right = normalize(np.cross(forward, up), [0.0, -1.0, 0.0])
    up = normalize(np.cross(right, forward), up)
    return right, forward, up


def transform_points_to_world(points, pose):
    transformed = points.copy()
    transformed[:, :3] = (
        points[:, :3] @ pose["rotation"].T + pose["position"].reshape(1, 3)
    ).astype(np.float32, copy=False)
    return transformed
