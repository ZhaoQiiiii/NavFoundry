#!/usr/bin/env python3
"""由 collision GLB 在内存中构建与 ROG 对齐的占据栅格。

唯一外部输入是 SCENE_DIR/output/3dgs.collision.glb。表面用三角形与体素
AABB 的分离轴判据保守标记；膨胀使用 ROG 的球形核，不读写 .occ。
"""

import os
import sys
import time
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

HORIZONTAL_MAX_ANGLE_DEG = 15.0
MIN_FLOOR_PATCH_AREA_M2 = 1.0
FOUR_NEIGHBORS_2D = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
EIGHT_NEIGHBORS_2D = np.ones((3, 3), dtype=bool)


def _load_world_mesh_function():
    """从既有 splat-transform 工具导入 load_world_mesh，不复制加载逻辑。"""
    tools_dir = Path(__file__).resolve().parent.parent / "splat-transform_tools"
    sys.path.insert(0, str(tools_dir))
    try:
        from mesh_to_pcd import load_world_mesh
    finally:
        sys.path.remove(str(tools_dir))
    return load_world_mesh


def load_mesh_grid(
    scene_path, *, height_range=(1.0, 2.0), max_support_gap=3.0, deadline=None
):
    """只读取固定 collision GLB，返回占位/膨胀栅格、坐标 origin 与导航域。"""
    glb_path = Path(scene_path) / GLB_RELATIVE_PATH
    mesh = _load_world_mesh_function()(glb_path, "splat-transform")
    occ, origin = voxelize_surface(mesh, DEFAULT_RESOLUTION)
    domain = build_navigation_domain(
        mesh,
        origin,
        occ.shape,
        DEFAULT_RESOLUTION,
        height_range=height_range,
        max_support_gap=max_support_gap,
        deadline=deadline,
    )
    return {
        "occ": occ,
        "occ_inflated": inflate_obstacles(occ, INFLATION_STEPS),
        "origin": origin,
        "resolution": DEFAULT_RESOLUTION,
        "dims": occ.shape,
        **domain,
    }


def _valid_triangles(mesh):
    """返回世界帧三角形，剔除零面积与非法坐标。"""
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
    return triangles


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError("导航域推断超时")


def voxelize_surface(mesh, resolution):
    """保守栅格化 mesh 表面；返回 (occupancy, origin)。

    origin 是体素 (0,0,0) 的世界坐标下界，并对齐全局格线
    ``floor(world / resolution)``。
    """
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"resolution 必须为正有限值: {resolution}")

    triangles = _valid_triangles(mesh)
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
    """Akenine-Möller 三角形/盒分离轴判据；边界接触算相交。

    ``half`` 可为标量或每轴半长向量。
    """
    half = np.asarray(half, dtype=np.float64)
    if half.ndim == 0:
        half = np.full(3, float(half))

    overlap = np.ones(len(a0), dtype=bool)
    for axis in range(3):
        low = np.minimum(np.minimum(a0[:, axis], a1[:, axis]), a2[:, axis])
        high = np.maximum(np.maximum(a0[:, axis], a1[:, axis]), a2[:, axis])
        overlap &= (low <= half[axis] + EPS) & (high >= -half[axis] - EPS)

    e0 = a1 - a0
    e1 = a2 - a1
    e2 = a0 - a2

    normal = np.cross(e0, e1)
    distance = -np.einsum("ij,ij->i", normal, a0)
    radius = np.abs(normal * half).sum(axis=1)
    overlap &= (distance <= radius + EPS) & (distance >= -radius - EPS)

    unit = np.eye(3)
    for edge in (e0, e1, e2):
        for axis in range(3):
            separating = np.cross(edge, unit[axis])
            radius = np.abs(separating * half).sum(axis=1)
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


def _xy_candidate_cells(triangles, dims_xy, origin_index, resolution):
    """三角形 XY 投影的候选格子；沿用原地图格线。"""
    xy = triangles[:, :, :2]
    tri_min = xy.min(axis=1)
    tri_max = xy.max(axis=1)
    lower = np.ceil(tri_min / resolution).astype(np.int64) - 1 - origin_index[:2]
    upper = np.floor(tri_max / resolution).astype(np.int64) - origin_index[:2]
    lower = np.maximum(lower, 0)
    upper = np.minimum(upper, np.asarray(dims_xy, dtype=np.int64) - 1)

    sizes = upper - lower + 1
    keep = np.all(sizes > 0, axis=1)
    if not np.any(keep):
        return None, None, None

    triangles = triangles[keep]
    lower = lower[keep]
    sizes = sizes[keep]
    counts = sizes.prod(axis=1)

    triangle_index = np.repeat(np.arange(len(triangles)), counts)
    starts = np.cumsum(counts) - counts
    flat_offset = np.arange(int(counts.sum())) - np.repeat(starts, counts)

    sx = sizes[triangle_index, 0]
    sy = sizes[triangle_index, 1]
    ix = lower[triangle_index, 0] + flat_offset % sx
    remainder = flat_offset // sx
    iy = lower[triangle_index, 1] + remainder % sy
    return triangles, triangle_index, np.stack([ix, iy], axis=1)


def _rasterize_footprints(triangles, dims_xy, origin, origin_index, resolution):
    """保守标记三角形 XY 覆盖的格子（忽略 Z 变化）。"""
    coverage = np.zeros(tuple(dims_xy), dtype=bool)
    selected, triangle_index, cells = _xy_candidate_cells(
        triangles, dims_xy, origin_index, resolution
    )
    if selected is None:
        return coverage

    centers = origin[:2] + (cells + 0.5) * resolution
    zero = np.zeros((len(cells), 1), dtype=np.float64)
    a0 = np.hstack([selected[triangle_index, 0, :2] - centers, zero])
    a1 = np.hstack([selected[triangle_index, 1, :2] - centers, zero])
    a2 = np.hstack([selected[triangle_index, 2, :2] - centers, zero])
    overlap = _triangle_box_overlap(a0, a1, a2, resolution * 0.5)
    if np.any(overlap):
        flat = cells[overlap, 0] * int(dims_xy[1]) + cells[overlap, 1]
        coverage.reshape(-1)[flat] = True
    return coverage


def _rasterize_wall_band(
    triangles, barrier, origin, origin_index, resolution, band_low, band_high
):
    """把与端点高度带实际相交的墙体三角形投影到 XY 屏障。"""
    selected, triangle_index, cells = _xy_candidate_cells(
        triangles, barrier.shape, origin_index, resolution
    )
    if selected is None:
        return

    centers = origin[:2] + (cells + 0.5) * resolution
    band_center = 0.5 * (band_low + band_high)
    half = np.array(
        [resolution * 0.5, resolution * 0.5, 0.5 * (band_high - band_low)],
        dtype=np.float64,
    )
    a0 = np.column_stack(
        [selected[triangle_index, 0, :2] - centers, selected[triangle_index, 0, 2] - band_center]
    )
    a1 = np.column_stack(
        [selected[triangle_index, 1, :2] - centers, selected[triangle_index, 1, 2] - band_center]
    )
    a2 = np.column_stack(
        [selected[triangle_index, 2, :2] - centers, selected[triangle_index, 2, 2] - band_center]
    )
    overlap = _triangle_box_overlap(a0, a1, a2, half)
    if np.any(overlap):
        flat = cells[overlap, 0] * int(barrier.shape[1]) + cells[overlap, 1]
        barrier.reshape(-1)[flat] = True


def _enclosed_interior(barrier):
    """从带 padding 的数组外缘对屏障补集做 8 邻域 flood fill。"""
    padded = np.pad(
        np.asarray(barrier, dtype=bool), 1, mode="constant", constant_values=False
    )
    free = ~padded
    labels, _ = ndimage.label(free, structure=EIGHT_NEIGHBORS_2D)
    outside = int(labels[0, 0])
    return (free & (labels != outside))[1:-1, 1:-1]


def _components_touching_regions(
    barrier_labels, barrier_count, region_labels, region_count
):
    """返回每个围合区域相邻的墙体屏障连通分量编号。"""
    touching = {}
    if barrier_count == 0 or region_count == 0:
        return touching

    boxes = ndimage.find_objects(barrier_labels)
    for component, box in enumerate(boxes, start=1):
        if box is None:
            continue
        x0 = max(box[0].start - 1, 0)
        x1 = min(box[0].stop + 1, barrier_labels.shape[0])
        y0 = max(box[1].start - 1, 0)
        y1 = min(box[1].stop + 1, barrier_labels.shape[1])

        component_mask = barrier_labels[x0:x1, y0:y1] == component
        adjacent = ndimage.binary_dilation(component_mask, structure=FOUR_NEIGHBORS_2D)
        adjacent_regions = region_labels[x0:x1, y0:y1][adjacent]
        for region_id in np.unique(adjacent_regions):
            if region_id > 0:
                touching.setdefault(int(region_id), []).append(component)
    return touching


def build_navigation_domain(
    mesh, origin, dims, resolution, height_range, max_support_gap, deadline=None
):
    """由世界帧 mesh 推断保守导航域。

    地板层取围合区域内 z < height_range[0] 的最低有效水平层；
    导航域从该层向上延伸 max_support_gap，且只覆盖地板覆盖的 XY。
    """
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"resolution 必须为正有限值: {resolution}")

    dims = tuple(int(v) for v in dims)
    if len(dims) != 3 or min(dims) <= 0:
        raise ValueError(f"dims 必须为三维正整数: {dims}")

    origin = np.asarray(origin, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin 必须为三个有限数值")

    height_low, height_high = float(height_range[0]), float(height_range[1])
    if not (np.isfinite(height_low) and np.isfinite(height_high)) or height_low >= height_high:
        raise ValueError(f"height_range 必须为递增有限区间: {height_range}")

    max_support_gap = float(max_support_gap)
    if not np.isfinite(max_support_gap) or max_support_gap < 0.0:
        raise ValueError(f"max_support_gap 必须为非负有限值: {max_support_gap}")

    origin_index = np.rint(origin / resolution).astype(np.int64)
    triangles = _valid_triangles(mesh)
    _check_deadline(deadline)

    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normal_z_ratio = np.abs(normals[:, 2]) / np.linalg.norm(normals, axis=1)
    cos_limit = np.cos(np.deg2rad(HORIZONTAL_MAX_ANGLE_DEG))
    sin_limit = np.sin(np.deg2rad(HORIZONTAL_MAX_ANGLE_DEG))
    horizontal = normal_z_ratio >= cos_limit
    vertical = normal_z_ratio <= sin_limit

    mean_z = triangles[:, :, 2].mean(axis=1)
    layer_index = np.floor(mean_z / resolution).astype(np.int64)

    valid_layer_coverage = {}
    floor_patch_count = 0
    below_height = horizontal & (mean_z < height_low)
    for layer in np.unique(layer_index[below_height]):
        _check_deadline(deadline)
        layer_triangles = triangles[below_height & (layer_index == layer)]
        coverage = _rasterize_footprints(
            layer_triangles, dims[:2], origin, origin_index, resolution
        )
        labels, component_count = ndimage.label(coverage, structure=FOUR_NEIGHBORS_2D)
        component_count = int(component_count)
        if component_count == 0:
            continue

        areas = ndimage.sum(
            coverage, labels, index=np.arange(1, component_count + 1)
        )
        valid_labels = [
            label
            for label, cell_count in zip(range(1, component_count + 1), areas)
            if float(cell_count) * resolution * resolution + EPS >= MIN_FLOOR_PATCH_AREA_M2
        ]
        if not valid_labels:
            continue
        valid = np.isin(labels, valid_labels)
        valid_layer_coverage[int(layer)] = valid
        floor_patch_count += len(valid_labels)

    _check_deadline(deadline)

    tri_z_min = triangles[:, :, 2].min(axis=1)
    tri_z_max = triangles[:, :, 2].max(axis=1)
    band_overlap = (tri_z_max > height_low + EPS) & (tri_z_min < height_high - EPS)
    wall_triangles = triangles[vertical & band_overlap]

    barrier = np.zeros(dims[:2], dtype=bool)
    for start in range(0, len(wall_triangles), TRIANGLE_CHUNK):
        _check_deadline(deadline)
        _rasterize_wall_band(
            wall_triangles[start : start + TRIANGLE_CHUNK],
            barrier,
            origin,
            origin_index,
            resolution,
            height_low,
            height_high,
        )
    _check_deadline(deadline)

    interior = _enclosed_interior(barrier)
    region_labels, region_count = ndimage.label(interior, structure=FOUR_NEIGHBORS_2D)
    region_count = int(region_count)
    barrier_labels, barrier_count = ndimage.label(barrier, structure=FOUR_NEIGHBORS_2D)
    barrier_count = int(barrier_count)
    touching_components = _components_touching_regions(
        barrier_labels, barrier_count, region_labels, region_count
    )

    floor_mask = np.zeros(dims, dtype=bool)
    navigation_mask = np.zeros(dims, dtype=bool)
    support_voxels = int(np.floor(max_support_gap / resolution + 1e-9))
    regions_with_floor = 0

    for region_id in range(1, region_count + 1):
        _check_deadline(deadline)
        region = region_labels == region_id
        candidate_layers = sorted(
            layer
            for layer, coverage in valid_layer_coverage.items()
            if np.any(coverage & region)
        )
        if not candidate_layers:
            continue

        regions_with_floor += 1
        floor_layer = candidate_layers[0]
        floor_voxel = int(floor_layer - origin_index[2])
        if not 0 <= floor_voxel < dims[2]:
            continue

        envelope = region.copy()
        for component in touching_components.get(region_id, []):
            envelope |= barrier_labels == component
        floor_coverage = valid_layer_coverage[floor_layer] & envelope

        floor_mask[:, :, floor_voxel] |= floor_coverage
        upper = min(dims[2], floor_voxel + support_voxels + 1)
        navigation_mask[:, :, floor_voxel:upper] |= floor_coverage[:, :, None]

    navigation_voxels = int(np.count_nonzero(navigation_mask))
    floor_voxels = int(np.count_nonzero(floor_mask))
    if navigation_voxels > 0:
        empty_reason = None
    elif region_count == 0:
        empty_reason = "没有由墙体围合的内部区域"
    elif not valid_layer_coverage:
        empty_reason = f"没有低于 {height_low:.2f} m 的有效水平地板层"
    elif regions_with_floor == 0:
        empty_reason = "围合区域内没有有效地板覆盖"
    else:
        empty_reason = "地板层不在栅格 Z 范围内"

    return {
        "floor_mask": floor_mask,
        "navigation_mask": navigation_mask,
        "boundary_stats": {
            "enclosed_regions": region_count,
            "floor_patches": floor_patch_count,
            "navigation_voxels": navigation_voxels,
            "floor_voxels": floor_voxels,
            "empty_reason": empty_reason,
        },
    }
