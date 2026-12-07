"""FAST-LIO paired BEV: sampling responsibilities."""

import numpy as np


def even_sample_indices(point_count, sample_count):
    point_count = max(0, int(point_count))
    sample_count = max(0, int(sample_count))
    if point_count == 0 or sample_count == 0:
        return np.empty(0, dtype=np.intp)
    if sample_count >= point_count:
        return np.arange(point_count, dtype=np.intp)
    positions = (np.arange(sample_count, dtype=np.float64) + 0.5) * (
        point_count / float(sample_count)
    )
    return np.floor(positions).astype(np.intp)


def proportional_chunk_quotas(counts, point_limit):
    counts = np.maximum(0, np.asarray(counts, dtype=np.int64))
    point_limit = max(0, int(point_limit))
    total = int(np.sum(counts, dtype=np.int64))
    if total == 0 or point_limit == 0:
        return np.zeros(counts.shape, dtype=np.int64)
    if total <= point_limit:
        return counts.copy()
    ideal = counts.astype(np.float64) * (point_limit / float(total))
    quotas = np.floor(ideal).astype(np.int64)
    remaining = point_limit - int(np.sum(quotas, dtype=np.int64))
    if remaining > 0:
        order = np.argsort(-(ideal - quotas), kind="stable")
        for index in order:
            if remaining <= 0:
                break
            if quotas[index] >= counts[index]:
                continue
            quotas[index] += 1
            remaining -= 1
    return quotas


def sample_chunks(chunks, render_stride, max_render_points, total_points=None):
    del total_points
    chunks = list(chunks)
    stride = max(1, int(render_stride))
    strided = [chunk[::stride] for chunk in chunks]
    counts = np.asarray([chunk.shape[0] for chunk in strided], dtype=np.int64)
    total = int(np.sum(counts, dtype=np.int64))
    point_limit = max(0, int(max_render_points))
    if point_limit > 0 and total > point_limit:
        quotas = proportional_chunk_quotas(counts, point_limit)
        selected = [
            chunk[even_sample_indices(chunk.shape[0], quota)]
            for chunk, quota in zip(strided, quotas)
            if quota > 0
        ]
    else:
        selected = [chunk for chunk in strided if chunk.shape[0] > 0]
    if selected:
        return selected[0] if len(selected) == 1 else np.concatenate(selected, axis=0)
    columns = chunks[0].shape[1] if chunks else 4
    return np.empty((0, columns), dtype=np.float32)


def voxel_downsample(points, voxel_size):
    voxel_size = float(voxel_size)
    if voxel_size <= 0.0 or points.shape[0] == 0:
        return points
    keys = np.floor(points[:, :3] / voxel_size).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    first.sort()
    return points[first]
