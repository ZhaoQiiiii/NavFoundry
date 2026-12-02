"""Exact first-point voxel grouping with collision-free bounded int64 packing.

For finite XYZ whose floor(XYZ / voxel_size) fits int64, voxel membership and
selected source-point order equal the unchanged vendor np.unique(axis=0) path.
Large packed key spaces explicitly fall back to that original grouping method.
No point threshold, voxel size, history length, or rendering behavior is changed.
"""
import numpy as np

IMPLEMENTATION = "packed_int64_first_point_exact_v1"


def voxel_downsample(points, voxel_size, metadata=None):
    info = {} if metadata is None else metadata
    voxel_size = float(voxel_size)
    if voxel_size <= 0.0 or points.shape[0] == 0:
        info["method"] = "unchanged"
        return points
    if not np.isfinite(points[:, :3]).all() or not np.isfinite(voxel_size):
        raise ValueError("nonfinite_xyz_or_voxel_size")
    floating_keys = np.floor(points[:, :3] / voxel_size)
    if np.any(floating_keys >= float(2**63)) or np.any(floating_keys < -float(2**63)):
        raise ValueError("voxel_coordinate_outside_int64")
    keys = floating_keys.astype(np.int64)
    low = np.array([keys[:, axis].min() for axis in range(3)], dtype=np.int64)
    high = np.array([keys[:, axis].max() for axis in range(3)], dtype=np.int64)
    # Use Python integers before any packing arithmetic to avoid overflow.
    spans = [int(high[i]) - int(low[i]) + 1 for i in range(3)]
    key_space = spans[0] * spans[1] * spans[2]
    info.update(spans=spans, packed_key_space=key_space)
    if key_space > np.iinfo(np.int64).max:
        info["method"] = "original_axis_unique_overflow_fallback"
        _, first = np.unique(keys, axis=0, return_index=True)
    else:
        info["method"] = "packed_int64_unique"
        # Mixed-radix encoding is injective over these bounded coordinates.
        # Every intermediate is nonnegative and below key_space <= INT64_MAX.
        packed = keys[:, 0] - low[0]
        packed *= spans[1]
        packed += keys[:, 1] - low[1]
        packed *= spans[2]
        packed += keys[:, 2] - low[2]
        _, first = np.unique(packed, return_index=True)
    first.sort()
    return points[first]
