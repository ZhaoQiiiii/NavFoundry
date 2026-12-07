#!/usr/bin/env python3
"""由 collision GLB 在内存中构建与 ROG 对齐的占据栅格。

唯一外部输入是 SCENE_DIR/output/3dgs.collision.glb。表面用三角形与体素
AABB 的分离轴判据保守标记；膨胀使用 ROG 的球形核，不读写 .occ。
"""

import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

DEFAULT_RESOLUTION = 0.1
GLB_RELATIVE_PATH = os.path.join("output", "3dgs.collision.glb")
GRID_MARGIN_VOXELS = 8
INFLATION_STEPS = 3
MAX_SUBDIVIDED_EDGE_VOXELS = 4
TRIANGLE_CHUNK = 2048
EPS = 1e-12


def _load_world_mesh_function():
    """从既有 splat-transform 工具导入 load_world_mesh，不复制加载逻辑。"""
    tools_dir = Path(__file__).resolve().parent.parent / "splat-transform_tools"
    sys.path.insert(0, str(tools_dir))
    try:
        from mesh_to_pcd import load_world_mesh
    finally:
        sys.path.remove(str(tools_dir))
    return load_world_mesh


def load_mesh_grid(scene_path):
    """只读取固定 collision GLB，返回占位/膨胀栅格与世界坐标 origin。"""
    glb_path = Path(scene_path) / GLB_RELATIVE_PATH
    mesh = _load_world_mesh_function()(glb_path, "splat-transform")
    occ, origin = voxelize_surface(mesh, DEFAULT_RESOLUTION)
    return {
        "occ": occ,
        "occ_inflated": inflate_obstacles(occ, INFLATION_STEPS),
        "origin": origin,
        "resolution": DEFAULT_RESOLUTION,
        "dims": occ.shape,
    }


def voxelize_surface(mesh, resolution):
    """保守栅格化 mesh 表面；返回 (occupancy, origin)。

    origin 是体素 (0,0,0) 的世界坐标下界，并对齐全局格线
    ``floor(world / resolution)``。
    """
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"resolution 必须为正有限值: {resolution}")

    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    if triangles.size == 0:
        raise ValueError("mesh 没有三角形")

    if not np.isfinite(triangles).all():
        raise ValueError("mesh 含非有限坐标")

    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1) * 0.5
    valid = np.isfinite(areas) & (areas > 0.0)
    triangles = triangles[valid]
    if len(triangles) == 0:
        raise ValueError("mesh 没有有效三角形")

    vertices = triangles.reshape(-1, 3)
    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)

    lower_index = np.floor(bounds_min / resolution).astype(np.int64) - GRID_MARGIN_VOXELS
    upper_index = np.floor(bounds_max / resolution).astype(np.int64) + GRID_MARGIN_VOXELS
    dims = tuple(int(v) for v in (upper_index - lower_index + 1))
    origin = lower_index.astype(np.float64) * resolution

    triangles = _subdivide_large_triangles(triangles, MAX_SUBDIVIDED_EDGE_VOXELS * resolution)

    occ = np.zeros(dims, dtype=bool)
    ny, nz = dims[1], dims[2]
    for start in range(0, len(triangles), TRIANGLE_CHUNK):
        chunk = triangles[start : start + TRIANGLE_CHUNK]
        _rasterize_chunk(chunk, occ, origin, lower_index, resolution)

    return occ, origin


def _subdivide_large_triangles(triangles, max_edge):
    """按最长边中点细分大三角形；并集与原三角形完全一致。"""
    pending = [triangles]
    result = []
    while pending:
        batch = pending.pop()
        if len(batch) == 0:
            continue
        edges = np.stack(
            [batch[:, 1] - batch[:, 0], batch[:, 2] - batch[:, 1], batch[:, 0] - batch[:, 2]],
            axis=1,
        )
        lengths = np.linalg.norm(edges, axis=2)
        split = lengths.max(axis=1) > max_edge
        if not np.any(split):
            result.append(batch)
            continue

        result.append(batch[~split])
        large = batch[split]
        which = np.argmax(lengths[split], axis=1)
        rows = np.arange(len(large))
        start_vertex = large[rows, which]
        end_vertex = large[rows, (which + 1) % 3]
        opposite = large[rows, (which + 2) % 3]
        midpoint = 0.5 * (start_vertex + end_vertex)
        pending.append(np.stack([start_vertex, midpoint, opposite], axis=1))
        pending.append(np.stack([midpoint, end_vertex, opposite], axis=1))

    return np.concatenate(result, axis=0)


def _rasterize_chunk(triangles, occ, origin, origin_index, resolution):
    """对一块三角形做候选体素 AABB 过滤 + 分离轴判据标记。"""
    dims = np.asarray(occ.shape, dtype=np.int64)
    tri_min = triangles.min(axis=1)
    tri_max = triangles.max(axis=1)

    lower = np.ceil(tri_min / resolution).astype(np.int64) - 1 - origin_index
    upper = np.floor(tri_max / resolution).astype(np.int64) - origin_index
    lower = np.maximum(lower, 0)
    upper = np.minimum(upper, dims - 1)
    sizes = upper - lower + 1
    counts = sizes.prod(axis=1)
    keep = counts > 0
    if not np.any(keep):
        return

    triangles = triangles[keep]
    lower = lower[keep]
    upper = upper[keep]
    sizes = sizes[keep]
    counts = counts[keep]

    triangle_index = np.repeat(np.arange(len(triangles)), counts)
    starts = np.cumsum(counts) - counts
    flat_offset = np.arange(int(counts.sum())) - np.repeat(starts, counts)

    sx = sizes[triangle_index, 0]
    sy = sizes[triangle_index, 1]
    ix = lower[triangle_index, 0] + flat_offset % sx
    remainder = flat_offset // sx
    iy = lower[triangle_index, 1] + remainder % sy
    iz = lower[triangle_index, 2] + remainder // sy

    v0 = triangles[triangle_index, 0]
    v1 = triangles[triangle_index, 1]
    v2 = triangles[triangle_index, 2]
    centers = origin + (np.stack([ix, iy, iz], axis=1) + 0.5) * resolution

    overlap = _triangle_box_overlap(v0 - centers, v1 - centers, v2 - centers, resolution * 0.5)
    if not np.any(overlap):
        return

    ny, nz = int(dims[1]), int(dims[2])
    flat = ix[overlap] * ny * nz + iy[overlap] * nz + iz[overlap]
    occ.reshape(-1)[flat] = True


def _triangle_box_overlap(a0, a1, a2, half):
    """Akenine-Möller 三角形/盒分离轴判据；边界接触算相交。"""
    overlap = np.ones(len(a0), dtype=bool)
    for axis in range(3):
        low = np.minimum(np.minimum(a0[:, axis], a1[:, axis]), a2[:, axis])
        high = np.maximum(np.maximum(a0[:, axis], a1[:, axis]), a2[:, axis])
        overlap &= (low <= half + EPS) & (high >= -half - EPS)

    e0 = a1 - a0
    e1 = a2 - a1
    e2 = a0 - a2

    normal = np.cross(e0, e1)
    distance = -np.einsum("ij,ij->i", normal, a0)
    radius = half * np.abs(normal).sum(axis=1)
    overlap &= (distance <= radius + EPS) & (distance >= -radius - EPS)

    unit = np.eye(3)
    for edge in (e0, e1, e2):
        for axis in range(3):
            separating = np.cross(edge, unit[axis])
            radius = half * np.abs(separating).sum(axis=1)
            p0 = np.einsum("ij,ij->i", separating, a0)
            p1 = np.einsum("ij,ij->i", separating, a1)
            p2 = np.einsum("ij,ij->i", separating, a2)
            low = np.minimum(np.minimum(p0, p1), p2)
            high = np.maximum(np.maximum(p0, p1), p2)
            overlap &= (low <= radius + EPS) & (high >= -radius - EPS)

    return overlap


def inflate_obstacles(occ, steps):
    """按 ROG 球形核膨胀；steps=1 使用完整 26 邻域特例。"""
    occ = np.asarray(occ, dtype=bool)
    steps = int(steps)
    if steps < 0:
        raise ValueError(f"steps 必须为非负整数: {steps}")
    if steps == 0:
        return occ.copy()
    if steps == 1:
        return ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), dtype=bool))
    distances = ndimage.distance_transform_edt(~occ)
    return distances <= float(steps)
