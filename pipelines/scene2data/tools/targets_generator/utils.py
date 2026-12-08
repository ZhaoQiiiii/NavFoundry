#!/usr/bin/env python3

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

DEFAULT_START_STRIDE = 3  # 起点候选池采样步长 (1=全采样)
DEFAULT_HEIGHT_RANGE = [1.0, 2.0]  # 飞行高度区间 (m)
DEFAULT_DISTURB = [0.20, 0.20, 0.0]  # 起点/目标统一扰动容差 (m)
MAX_TARGET_DISTANCE_M = 4.5  # 目标间距上限，取 planning_horizon=5.0m 的 90%

# 当前 SUPER collect 配置 (collect.yaml.in) 的虚拟边界:
# inflation_resolution=0.1, inflation_step=3, ground=-1.5, ceil=6.0
VIRTUAL_GROUND_HEIGHT = -1.5
VIRTUAL_CEIL_HEIGHT = 6.0
INFLATION_RESOLUTION = 0.1
INFLATION_STEP = 3
VIRTUAL_Z_MIN = VIRTUAL_GROUND_HEIGHT + INFLATION_RESOLUTION * (1 + INFLATION_STEP)  # -1.1
VIRTUAL_Z_MAX = VIRTUAL_CEIL_HEIGHT - INFLATION_RESOLUTION * (1 + INFLATION_STEP)  # 5.6

GROUND_SUPPORT_GAP_M = 3.0
HEIGHT_BAND_EPS = 1e-9  # 排除仅因浮点误差接触高度带边界的体素


def _origin_index(grid_ctx):
    res = float(grid_ctx["resolution"])
    return np.rint(np.asarray(grid_ctx["origin"], dtype=np.float64) / res).astype(np.int64)


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError("目标点生成超时")


def world_to_grid(point, grid_ctx, dimension="3D"):
    # 世界坐标 → 体素栅格索引 (与 ROG ORIGIN_AT_CORNER 的 floor(pos/res) 一致)

    res = float(grid_ctx["resolution"])
    dims = grid_ctx["dims"]
    origin_index = _origin_index(grid_ctx)

    ix = int(np.floor(point[0] / res)) - int(origin_index[0])
    iy = int(np.floor(point[1] / res)) - int(origin_index[1])

    if dimension == "2D":
        if 0 <= ix < dims[0] and 0 <= iy < dims[1]:
            return ix, iy
        return None, None

    iz = int(np.floor(point[2] / res)) - int(origin_index[2])
    if 0 <= ix < dims[0] and 0 <= iy < dims[1] and 0 <= iz < dims[2]:
        return ix, iy, iz
    return None, None, None


def _spherical_inflation(mask, steps):
    # 与 mesh_grid.inflate_obstacles 相同的球形核语义
    mask = np.asarray(mask, dtype=bool)
    if steps <= 0:
        return mask.copy()
    if steps == 1:
        return ndimage.binary_dilation(
            mask, structure=np.ones((3, 3, 3), dtype=bool)
        )
    distances = ndimage.distance_transform_edt(~mask)
    return distances <= float(steps)


def prepare_navigation_space(grid_ctx, deadline=None):
    # 在导航域上预计算安全掩码、6 邻域连通标签与目标候选池 (每次启动只构建一次)

    if "navigation_mask" not in grid_ctx or "floor_mask" not in grid_ctx:
        raise ValueError(
            "缺少 navigation_mask/floor_mask：导航域必须由 collision GLB 几何推断提供"
        )

    occ_inf = np.asarray(grid_ctx["occ_inflated"], dtype=bool)
    navigation_mask = np.asarray(grid_ctx["navigation_mask"], dtype=bool)
    floor_mask = np.asarray(grid_ctx["floor_mask"], dtype=bool)
    dims = tuple(occ_inf.shape)
    if navigation_mask.shape != dims or floor_mask.shape != dims:
        raise ValueError("navigation_mask/floor_mask 形状必须与 occ_inflated 一致")

    res = float(grid_ctx["resolution"])
    origin = np.asarray(grid_ctx["origin"], dtype=np.float64)

    _check_deadline(deadline)
    # 额外一格净空: 膨胀图再做一次 26 邻域闭包
    obstacle_clearance = ndimage.binary_dilation(
        occ_inf, structure=np.ones((3, 3, 3), dtype=bool)
    )
    _check_deadline(deadline)

    # 域边界禁入带: 与障碍相同的 3 格球形膨胀 + 1 格 26 邻域净空;
    # 数组外部按禁入处理, 因此先按净空宽度做 False padding。
    steps = INFLATION_STEP
    padded_navigation = np.pad(
        navigation_mask, steps + 1, mode="constant", constant_values=False
    )
    boundary_clearance_padded = ndimage.binary_dilation(
        _spherical_inflation(~padded_navigation, steps),
        structure=np.ones((3, 3, 3), dtype=bool),
    )
    pad = steps + 1
    boundary_clearance = boundary_clearance_padded[pad:-pad, pad:-pad, pad:-pad]
    _check_deadline(deadline)

    # 逐列最近地板查询; 支撑只来自原始地板覆盖, 不来自已膨胀的障碍
    support = np.zeros(dims, dtype=bool)
    support_gap_voxels = int(np.floor(GROUND_SUPPORT_GAP_M / res + 1e-9))
    nearest = np.full(dims[:2], -10**9, dtype=np.int64)
    for k in range(dims[2]):
        nearest[floor_mask[:, :, k]] = k
        support[:, :, k] = (k - nearest) <= support_gap_voxels
        if k % 8 == 0:
            _check_deadline(deadline)

    interior = np.zeros(dims, dtype=bool)
    if min(dims) >= 3:
        interior[1:-1, 1:-1, 1:-1] = True
    z_centers = origin[2] + (np.arange(dims[2]) + 0.5) * res
    z_valid = (z_centers > VIRTUAL_Z_MIN) & (z_centers < VIRTUAL_Z_MAX)

    safe_mask = (
        interior
        & ~boundary_clearance
        & ~obstacle_clearance
        & support
        & z_valid[None, None, :]
    )
    grid_ctx["safe_mask"] = safe_mask
    grid_ctx["component_labels"] = ndimage.label(
        safe_mask, structure=ndimage.generate_binary_structure(3, 1)
    )[0]

    z_low = origin[2] + np.arange(dims[2]) * res
    z_high = z_low + res
    height_band = (z_high > DEFAULT_HEIGHT_RANGE[0] + HEIGHT_BAND_EPS) & (
        z_low < DEFAULT_HEIGHT_RANGE[1] - HEIGHT_BAND_EPS
    )
    grid_ctx["target_pool"] = np.argwhere(
        safe_mask & height_band[None, None, :]
    ).astype(np.int64)
    _check_deadline(deadline)


def is_point_safe(pos, grid_ctx, clearance_voxels=1):
    # 检查点是否位于可飞自由空间; 任何净空参数都不能绕过导航域

    if "safe_mask" not in grid_ctx:
        prepare_navigation_space(grid_ctx)

    ix, iy, iz = world_to_grid(pos, grid_ctx)
    if ix is None:
        return False

    if not grid_ctx["safe_mask"][ix, iy, iz]:
        return False
    if clearance_voxels == 1:
        return True

    # 非默认净空时在安全掩码之上叠加直接邻域检查
    occ_inf = grid_ctx["occ_inflated"]
    dims = grid_ctx["dims"]
    c = clearance_voxels

    x0, x1 = max(0, ix - c), min(dims[0] - 1, ix + c)
    y0, y1 = max(0, iy - c), min(dims[1] - 1, iy + c)
    z0, z1 = max(0, iz - c), min(dims[2] - 1, iz + c)
    if np.any(occ_inf[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1]):
        return False

    return True


def _zone_voxel_range(pos, disturb, grid_ctx):
    # 容差矩形触及的全部体素索引; 越界返回 None

    res = float(grid_ctx["resolution"])
    dims = np.asarray(grid_ctx["dims"], dtype=np.int64)
    origin_index = _origin_index(grid_ctx)
    half = np.asarray(disturb, dtype=np.float64)
    center = np.asarray(pos, dtype=np.float64)

    low = np.ceil((center - half) / res).astype(np.int64) - 1 - origin_index
    high = np.floor((center + half) / res).astype(np.int64) - origin_index

    if np.any(low < 0) or np.any(high >= dims):
        return None, None
    return low, high


def is_disturb_zone_safe(pos, disturb, grid_ctx, deadline=None):
    # 检查完整扰动容差矩形 (含中间体素) 与地图边界

    _check_deadline(deadline)
    if "safe_mask" not in grid_ctx:
        prepare_navigation_space(grid_ctx, deadline=deadline)

    low, high = _zone_voxel_range(pos, disturb, grid_ctx)
    if low is None:
        return False

    block = grid_ctx["safe_mask"][
        low[0] : high[0] + 1, low[1] : high[1] + 1, low[2] : high[2] + 1
    ]
    return bool(np.all(block))


def _segment_intersects_box(p0, p1, box_min, box_max, eps=1e-12):
    t_min, t_max = 0.0, 1.0
    direction = p1 - p0
    for axis in range(3):
        if abs(direction[axis]) < 1e-15:
            if p0[axis] < box_min[axis] - eps or p0[axis] > box_max[axis] + eps:
                return False
            continue
        t1 = (box_min[axis] - eps - p0[axis]) / direction[axis]
        t2 = (box_max[axis] + eps - p0[axis]) / direction[axis]
        if t1 > t2:
            t1, t2 = t2, t1
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
        if t_min > t_max:
            return False
    return True


def _supercover_segment(p0, p1, grid_ctx, deadline=None):
    # 线段经过的全部体素 (闭盒相交); 用于端点接入检查

    res = float(grid_ctx["resolution"])
    origin = np.asarray(grid_ctx["origin"], dtype=np.float64)
    origin_index = _origin_index(grid_ctx)
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)

    low = np.ceil(np.minimum(p0, p1) / res).astype(np.int64) - 1 - origin_index
    high = np.floor(np.maximum(p0, p1) / res).astype(np.int64) - origin_index

    voxels = []
    checked = 0
    for ix in range(int(low[0]), int(high[0]) + 1):
        for iy in range(int(low[1]), int(high[1]) + 1):
            for iz in range(int(low[2]), int(high[2]) + 1):
                box_min = origin + np.array([ix, iy, iz], dtype=np.float64) * res
                if _segment_intersects_box(p0, p1, box_min, box_min + res):
                    voxels.append((ix, iy, iz))
                checked += 1
                if deadline is not None and checked % 64 == 0:
                    _check_deadline(deadline)
    return voxels


def segment_is_safe(start, goal, grid_ctx, deadline=None):
    """连续两点之间的直线是否全程位于安全可飞体素内。"""
    if "safe_mask" not in grid_ctx:
        prepare_navigation_space(grid_ctx, deadline=deadline)
    dims = grid_ctx["dims"]
    safe_mask = grid_ctx["safe_mask"]
    for voxel in _supercover_segment(start, goal, grid_ctx, deadline=deadline):
        if any(value < 0 or value >= dim for value, dim in zip(voxel, dims)):
            return False
        if not safe_mask[voxel]:
            return False
    return True


def _endpoint_component(pos, disturb, grid_ctx, labels, deadline=None):
    # 端点容差区域与端点到体素中心线段必须同属一个非零分量

    low, high = _zone_voxel_range(pos, disturb, grid_ctx)
    if low is None:
        return None

    block = labels[low[0] : high[0] + 1, low[1] : high[1] + 1, low[2] : high[2] + 1]
    component = int(block.flat[0])
    if component == 0 or not np.all(block == component):
        return None

    index = world_to_grid(pos, grid_ctx)
    if index[0] is None:
        return None
    if int(labels[index]) != component:
        return None

    dims = grid_ctx["dims"]
    center = np.asarray(grid_ctx["origin"], dtype=np.float64) + (
        np.asarray(index, dtype=np.float64) + 0.5
    ) * float(grid_ctx["resolution"])
    for voxel in _supercover_segment(pos, center, grid_ctx, deadline=deadline):
        if any(v < 0 or v >= d for v, d in zip(voxel, dims)):
            return None
        if int(labels[voxel]) != component:
            return None
    return component


def are_points_connected(start, goal, grid_ctx, disturb=(0.20, 0.20, 0.0), deadline=None):
    # 两个容差区域及端点接入线段处于同一安全分量

    if "component_labels" not in grid_ctx:
        prepare_navigation_space(grid_ctx, deadline=deadline)

    labels = grid_ctx["component_labels"]
    start_component = _endpoint_component(start, disturb, grid_ctx, labels, deadline=deadline)
    if start_component is None:
        return False
    goal_component = _endpoint_component(goal, disturb, grid_ctx, labels, deadline=deadline)
    if goal_component is None:
        return False
    return start_component == goal_component


def validate_output_path(path, grid_ctx, deadline=None):
    # 把路径位置规范化为任务文本的三位小数, 再对规范化结果复查全路径

    normalized = copy.deepcopy(path)
    for node in normalized:
        node["pos"] = [float(f"{value:.3f}") for value in node["pos"]]

    min_dist, max_dist = calc_distance_constraints(grid_ctx)
    positions = [node["pos"] for node in normalized]

    for index, pos in enumerate(positions):
        _check_deadline(deadline)
        if not (DEFAULT_HEIGHT_RANGE[0] <= pos[2] <= DEFAULT_HEIGHT_RANGE[1]):
            return None
        if not is_point_safe(pos, grid_ctx):
            return None
        if not is_disturb_zone_safe(pos, DEFAULT_DISTURB, grid_ctx, deadline=deadline):
            return None
        if index == 0:
            continue

        previous = positions[index - 1]
        distance = float(np.linalg.norm(np.asarray(pos) - np.asarray(previous)))
        if distance < min_dist or distance > max_dist:
            return None
        if not are_points_connected(
            previous, pos, grid_ctx, disturb=DEFAULT_DISTURB, deadline=deadline
        ):
            return None
        if not segment_is_safe(
            previous, pos, grid_ctx, deadline=deadline
        ):
            return None

    return normalized


def build_start_pool_from_targets(grid_ctx, deadline=None):
    # stride 池为空时，只对目标候选体素中心执行与起点相同的安全检查
    target_pool = grid_ctx.get("target_pool")
    if target_pool is None or len(target_pool) == 0:
        return []

    origin = np.asarray(grid_ctx["origin"], dtype=np.float64)
    res = float(grid_ctx["resolution"])
    height_low, height_high = DEFAULT_HEIGHT_RANGE
    pool = []
    seen = set()
    chunk_size = 1024

    for start in range(0, len(target_pool), chunk_size):
        _check_deadline(deadline)
        for index in target_pool[start : start + chunk_size]:
            index = tuple(int(value) for value in index)
            pos = [
                float(origin[0] + (index[0] + 0.5) * res),
                float(origin[1] + (index[1] + 0.5) * res),
                float(origin[2] + (index[2] + 0.5) * res),
            ]
            if pos[2] < height_low or pos[2] > height_high:
                continue

            key = tuple(round(value, 4) for value in pos)
            if key in seen:
                continue
            if not is_point_safe(pos, grid_ctx):
                continue
            if not is_disturb_zone_safe(
                pos, DEFAULT_DISTURB, grid_ctx, deadline=deadline
            ):
                continue

            seen.add(key)
            pool.append(pos)

    return pool


def nearest_safe_start(position, grid_ctx, max_distance=1.5, deadline=None):
    """Return the nearest disturb-safe target-pool point to a resume position."""
    if "safe_mask" not in grid_ctx:
        prepare_navigation_space(grid_ctx, deadline=deadline)
    pool = grid_ctx.get("target_pool")
    if pool is None or len(pool) == 0:
        return None
    origin = np.asarray(grid_ctx["origin"], dtype=np.float64)
    res = float(grid_ctx["resolution"])
    world = origin + (np.asarray(pool, dtype=np.float64) + 0.5) * res
    distances = np.linalg.norm(world - np.asarray(position, dtype=np.float64),
                               axis=1)
    for index in np.argsort(distances):
        if distances[index] > max_distance:
            break
        _check_deadline(deadline)
        candidate = [float(value) for value in world[index]]
        if not is_point_safe(candidate, grid_ctx):
            continue
        if not is_disturb_zone_safe(
                candidate, DEFAULT_DISTURB, grid_ctx, deadline=deadline):
            continue
        if not check_ground_below(candidate, grid_ctx):
            continue
        return candidate
    return None


def sample_start_position(grid_ctx, deadline=None):
    # 两阶段初始位置生成: 首次构建候选池, 后续顺序取用直至耗尽

    height_range = DEFAULT_HEIGHT_RANGE
    stride = DEFAULT_START_STRIDE

    pool_key = "start_pool"

    _check_deadline(deadline)

    # 阶段 A：构建候选池 (仅首次)
    if pool_key not in grid_ctx:
        if "safe_mask" not in grid_ctx:
            prepare_navigation_space(grid_ctx, deadline=deadline)
        occ_inf = grid_ctx["occ_inflated"]
        origin = grid_ctx["origin"]
        dims = grid_ctx["dims"]
        res = grid_ctx["resolution"]
        nx, ny, nz = dims

        # Z 层范围: height_range → 栅格索引
        iz_min = int((height_range[0] - origin[2]) / res)
        iz_max = int((height_range[1] - origin[2]) / res)
        iz_min = max(0, iz_min)
        iz_max = min(nz - 1, iz_max)

        if iz_min > iz_max:
            print(f"错误: height_range {height_range} 超出栅格 Z 范围！")
            grid_ctx[pool_key] = []
            return None

        pool = []
        s = stride
        for iz in range(iz_min, iz_max + 1):
            _check_deadline(deadline)
            zw = origin[2] + (iz + 0.5) * res
            # 按实际世界坐标过滤, 避免栅格层取整生成高于 2.0 m 的起点
            if zw < height_range[0] or zw > height_range[1]:
                continue

            for ix in range(0, nx, s):
                wx = origin[0] + (ix + 0.5) * res

                for iy in range(0, ny, s):
                    wy = origin[1] + (iy + 0.5) * res
                    pos = [wx, wy, zw]
                    # 统一安全掩码 (净空/支撑/虚拟边界) + 完整扰动区域
                    if not is_point_safe(pos, grid_ctx):
                        continue
                    if not is_disturb_zone_safe(pos, DEFAULT_DISTURB, grid_ctx, deadline=deadline):
                        continue

                    pool.append(pos)

        if pool:
            grid_ctx["start_pool_source"] = "stride"
        else:
            pool = build_start_pool_from_targets(grid_ctx, deadline=deadline)
            grid_ctx["start_pool_source"] = (
                "safe_pool_fallback" if pool else "empty"
            )

        random.shuffle(pool)
        grid_ctx[pool_key] = pool
        grid_ctx["start_pool_idx"] = 0

    # 阶段 B：扫描候选池, 跳过已成功使用 + 本轮任务组已尝试的位置
    pool = grid_ctx[pool_key]
    used = grid_ctx.setdefault("used_start_positions", set())
    tried = grid_ctx.setdefault("tried_this_group", set())

    for idx in range(len(pool)):
        pos = list(pool[idx])
        key = tuple(round(v, 4) for v in pos)
        if key in used or key in tried:
            continue
        tried.add(key)
        grid_ctx["_last_start_pos"] = key
        return pos

    grid_ctx["_last_start_pos"] = None
    return None


def check_ground_below(pos, grid_ctx, max_gap=3.0):
    # 检查目标点下方是否存在原始地板支撑 (不悬空超过 max_gap 米)

    if "floor_mask" not in grid_ctx:
        raise ValueError("缺少 floor_mask：地板支撑必须来自原始地板覆盖")

    ix, iy, iz = world_to_grid(pos, grid_ctx)
    if ix is None:
        return False

    floor_mask = grid_ctx["floor_mask"]
    origin = grid_ctx["origin"]
    res = grid_ctx["resolution"]

    # 向下扫描找最近的地板覆盖体素; 墙或膨胀空隙不算地板
    for iz2 in range(iz, -1, -1):
        if floor_mask[ix, iy, iz2]:
            floor_z = origin[2] + (iz2 + 0.5) * res
            if abs(pos[2] - floor_z) > max_gap:
                return False
            return True

    return False


#
# Misc
#


def load_exclude_points(path):
    """读取 Goal Sender 记录的目标失败区域；坏行直接跳过。"""
    if not path:
        return []
    source = Path(path)
    if not source.is_file():
        return []
    points = []
    for line in source.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        target = payload.get("target") or {}
        try:
            point = (
                float(target["x"]),
                float(target["y"]),
                float(target["z"]),
            )
            radius = float(payload.get("radius_m", 2.0))
        except (KeyError, TypeError, ValueError):
            continue
        if radius <= 0:
            continue
        points.append({"pos": point, "radius_m": radius})
    return points


def is_point_excluded(pos, exclusions):
    if not exclusions:
        return False
    x, y, z = (float(value) for value in pos[:3])
    for item in exclusions:
        ex, ey, ez = item["pos"]
        radius = item["radius_m"]
        if (x - ex) ** 2 + (y - ey) ** 2 + (z - ez) ** 2 <= radius ** 2:
            return True
    return False


def calc_distance_constraints(grid_ctx):
    # 根据场景占据率动态计算目标点之间的合理距离区间

    occ_inf = grid_ctx["occ_inflated"]
    total = occ_inf.size
    occ_vox = int(np.sum(occ_inf))
    free_ratio = 1.0 - occ_vox / total

    min_dist = 2.0 * (free_ratio / 0.50) ** 0.5
    max_dist = 8.0 * (free_ratio / 0.50) ** (1.0 / 3.0)

    min_dist = float(np.clip(min_dist, 1.0, 3.0))
    max_dist = float(np.clip(max_dist, 5.0, 10.0))
    max_dist = float(min(max_dist, MAX_TARGET_DISTANCE_M))
    return min_dist, max_dist


def path_to_txt_body(path):
    """单条路径 → 文本行列表 (不含 Group / #C / #P 头)"""
    lines = []

    start_node = path[0]
    start_pos = start_node["pos"]
    start_roll = start_node.get("roll", 0.0)
    start_pitch = start_node.get("pitch", 0.0)
    start_yaw = start_node.get("yaw", 0.0)
    lines.append(
        f"{start_pos[0]:.3f} {start_pos[1]:.3f} {start_pos[2]:.3f} "
        f"{start_roll:.3f} {start_pitch:.3f} {start_yaw:.3f}"
    )

    for i in range(1, len(path)):
        node = path[i]
        target_pos = node["pos"]
        target_yaw = node["yaw"]
        disturb = node["disturb"]
        lines.append(
            f"{target_pos[0]:.3f} {target_pos[1]:.3f} {target_pos[2]:.3f} "
            f"{disturb[0]:.2f} {disturb[1]:.2f} {disturb[2]:.2f} "
            f"{target_yaw:.3f}"
        )

    return lines


def targets_path_to_txt(path, group_id):
    # Targets Path → Tasks Text
    txt_content = [f"Group {group_id}"]
    txt_content.extend(path_to_txt_body(path))
    return "\n".join(txt_content)
