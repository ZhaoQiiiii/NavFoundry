"""Coordinate normalization helpers for the unified sequence contract."""

import numpy as np


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if bool(np.any(norms <= 0)):
        raise ValueError("quaternion must be non-zero")
    return q / norms


def quat_conjugate(q):
    q = np.asarray(q, dtype=np.float64)
    result = q.copy()
    result[..., 1:] *= -1.0
    return result


def quat_multiply(left, right):
    """Multiply wxyz quaternions, supporting broadcasting over rows."""
    lw, lx, ly, lz = np.moveaxis(np.asarray(left, dtype=np.float64), -1, 0)
    rw, rx, ry, rz = np.moveaxis(np.asarray(right, dtype=np.float64), -1, 0)
    return np.stack([
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ], axis=-1)


def rotation_from_quaternion(q):
    w, x, y, z = quat_normalize(q)
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
         2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
         2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w),
         1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def quaternion_from_rotation(rotation):
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        w = (matrix[2, 1] - matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        w = (matrix[0, 2] - matrix[2, 0]) / scale
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        w = (matrix[1, 0] - matrix[0, 1]) / scale
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale
    return quat_normalize(np.asarray([w, x, y, z], dtype=np.float64))


def normalize_pose_sequence(p, q, *, v=None, a=None, j=None):
    """Anchor frame 0 at identity and return normalized arrays plus transform."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p):
        raise ValueError("invalid_sequence_positions")
    if q.ndim != 2 or q.shape != (len(p), 4):
        raise ValueError("invalid_sequence_quaternions")
    if not bool(np.all(np.isfinite(p))) or not bool(np.all(np.isfinite(q))):
        raise ValueError("nonfinite_sequence_pose")
    q = quat_normalize(q)
    p0 = p[0].copy()
    q0 = q[0].copy()
    rotation = rotation_from_quaternion(q0)
    p_normalized = (p - p0) @ rotation
    inverse = quat_conjugate(q0)
    q_normalized = quat_normalize(quat_multiply(inverse[None, :], q))
    for row in range(1, len(q_normalized)):
        if float(np.dot(q_normalized[row], q_normalized[row - 1])) < 0.0:
            q_normalized[row] = -q_normalized[row]
    if float(np.dot(q_normalized[0], [1.0, 0.0, 0.0, 0.0])) < 0.0:
        q_normalized *= -1.0
    result = {"p": p_normalized, "q": q_normalized}
    for key, values in (("v", v), ("a", a), ("j", j)):
        if values is None:
            continue
        array = np.asarray(values, dtype=np.float64)
        if array.shape != (len(p), 3) or not bool(np.all(np.isfinite(array))):
            raise ValueError("invalid_sequence_derivatives")
        result[key] = array @ rotation
    world = np.eye(4, dtype=np.float64)
    world[:3, :3] = rotation
    world[:3, 3] = p0
    return result, world.tolist()
