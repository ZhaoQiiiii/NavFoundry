"""Shared ViPE analysis-unit identity and pose validation contracts."""
import numpy as np


def validate_pose(c2w, intrinsics, indexes, frame_count):
    c2w, intrinsics, indexes = np.asarray(c2w), np.asarray(intrinsics), np.asarray(indexes)
    n = len(indexes)
    if not n or c2w.shape != (n, 4, 4) or intrinsics.shape != (n, 4):
        raise ValueError("pose_intrinsics_index_count_mismatch")
    if not np.issubdtype(indexes.dtype, np.integer) or (indexes < 0).any() or (indexes >= frame_count).any() or (np.diff(indexes) <= 0).any():
        raise ValueError("pose_frame_index_invalid")
    if not np.isfinite(c2w).all() or not np.isfinite(intrinsics).all():
        raise ValueError("nonfinite_pose_or_intrinsics")
    rot = c2w[:, :3, :3]
    if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=.005) or not np.allclose(np.linalg.det(rot), 1, atol=.005):
        raise ValueError("rotation_matrix_invalid")
    if not np.allclose(c2w[:, 3], [0, 0, 0, 1]) or (intrinsics[:, :2] <= 0).any():
        raise ValueError("pose_homogeneous_or_focal_invalid")
    return c2w, intrinsics, indexes


def units(plan):
    """New inference windows, or immutable legacy segment records."""
    return plan.get("windows", plan.get("segments", []))


def unit_id(record):
    return record.get("window_id") or record.get("analysis_window_id") or record["segment_id"]


def unit_reference(record):
    key = "analysis_window_id" if "window_id" in record or "analysis_window_id" in record else "segment_id"
    return {key: unit_id(record)}
