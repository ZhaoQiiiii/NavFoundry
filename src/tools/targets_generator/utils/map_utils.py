#!/usr/bin/env python3

import os
import pickle
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from utils.annotation_utils import check_bbox_inside

#
# Occupancy Map
#


def read_occ_file(occ_path):
    """读取单个 .occ 文件 (44B header + uint8 体素数据).

    Header 结构:
        dims[3]  i32      (12 bytes, 偏移 0–11)
        origin[3] f64     (24 bytes, 偏移 12–35)
        resolution f64    (8 bytes,  偏移 36–43)

    Returns:
        (occ_bool, origin, resolution, dims)
        - occ_bool:   np.ndarray (nx, ny, nz), dtype bool
        - origin:     np.ndarray (3,), dtype float64
        - resolution: float
        - dims:       (nx, ny, nz)
    """

    with open(occ_path, "rb") as f:
        header = f.read(44)
        occ = np.fromfile(f, dtype=np.uint8)

    dims_raw = np.frombuffer(header[:12], dtype=np.int32)
    origin_raw = np.frombuffer(header[12:36], dtype=np.float64)
    resolution = float(np.frombuffer(header[36:44], dtype=np.float64)[0])

    dims = (int(dims_raw[0]), int(dims_raw[1]), int(dims_raw[2]))
    origin = origin_raw.astype(np.float64)
    occ = occ.reshape(dims).astype(bool)

    return occ, origin, resolution, dims


def load_occ_grid(scene_path, scene_name):
    """加载原始与预膨胀占用栅格, 返回 grid_ctx 字典.

    自动检测 3dgs.occ / 3dgs_inflated.occ, 任一缺失则从八叉树现场生成。
    两文件共享 origin / resolution / dims。

    膨胀图与 gcopter 共读同一份文件, 确保膨胀障碍模型与体素栅格相位严格一致。
    """

    occ_path = os.path.join(scene_path, "3dgs.occ")
    inflated_path = os.path.join(scene_path, "3dgs_inflated.occ")

    if not os.path.exists(occ_path) or not os.path.exists(inflated_path):
        # 缺失则用同一个八叉树解码器现场生成 (同时产出原始图与膨胀图, 保证与 gcopter 一致)
        st_tools = os.path.join(os.path.dirname(__file__), "..", "..", "splat-transform_tools")
        sys.path.insert(0, st_tools)
        try:
            from voxel_octree import convert as octree_to_occ
        except ImportError as e:
            print(f"错误: 无法导入 voxel_octree ({e}), 且 .occ 不存在: {occ_path}")
            sys.exit(1)
        try:
            print("3dgs.occ / 3dgs_inflated.occ 不存在, 正在从八叉树生成...")
            octree_to_occ(scene_path, resolution=0.1, base="3dgs")
        except Exception as e:
            print(f"错误: 从八叉树生成 .occ 失败: {e}")
            sys.exit(1)

    occ, origin, resolution, dims = read_occ_file(occ_path)
    occ_inflated, _, _, _ = read_occ_file(inflated_path)

    print(
        f"加载占用栅格: dims={dims}, res={resolution}m, "
        f"占用格 {int(occ.sum())}/{occ.size}, 膨胀占用格 {int(occ_inflated.sum())}/{occ_inflated.size}"
    )

    return {
        "occ": occ,
        "occ_inflated": occ_inflated,
        "origin": origin,
        "resolution": resolution,
        "dims": dims,
    }


def world_to_grid(point, grid_ctx, dimension="3D"):
    """世界坐标 → 体素栅格索引.

    Args:
        point:     [x, y] 或 [x, y, z] (取决于 dimension)
        grid_ctx:  栅格上下文字典 (含 origin / resolution / dims)
        dimension: "2D" 仅 XY, "3D" 完整 XYZ (默认)

    Returns:
        越界返回 (None, None) 或 (None, None, None)。
    """

    origin = grid_ctx["origin"]
    res = grid_ctx["resolution"]
    dims = grid_ctx["dims"]

    ix = int(np.floor((point[0] - origin[0]) / res))
    iy = int(np.floor((point[1] - origin[1]) / res))

    if dimension == "2D":
        if 0 <= ix < dims[0] and 0 <= iy < dims[1]:
            return ix, iy
        return None, None

    iz = int(np.floor((point[2] - origin[2]) / res))
    if 0 <= ix < dims[0] and 0 <= iy < dims[1] and 0 <= iz < dims[2]:
        return ix, iy, iz
    return None, None, None


def trace_ray_3d(start, direction, max_dist, grid_ctx):
    """3D DDA (Amanatides & Woo) 体素遍历.

    从 start 沿 direction 追踪, 最多 max_dist 米。
    使用 grid_ctx["occ"] (原始栅格) 进行命中判定。

    Args:
        start:     射线起点 [x, y, z]
        direction: 已归一化的方向向量 [dx, dy, dz]
        max_dist:  最大追踪距离 (m)
        grid_ctx:  栅格上下文字典

    Returns:
        (first_hit_xyz, distance) — first_hit_xyz 为首个命中体素中心坐标 (None 表示无命中),
        distance 为命中距离 (无命中时返回 float("inf")).
    """

    occ = grid_ctx["occ"]
    origin = grid_ctx["origin"]
    res = grid_ctx["resolution"]
    dims = grid_ctx["dims"]
    nx, ny, nz = dims

    start = np.asarray(start, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)

    if max_dist < 1e-10:
        ix, iy, iz = world_to_grid(start, grid_ctx)
        if ix is not None and occ[ix, iy, iz]:
            hit = origin + (np.array([ix, iy, iz], dtype=np.float64) + 0.5) * res
            return hit, 0.0
        return None, float("inf")

    start_grid = (start - origin) / res

    ix = int(np.floor(start_grid[0]))
    iy = int(np.floor(start_grid[1]))
    iz = int(np.floor(start_grid[2]))

    # 步进方向
    step_x = 1 if direction[0] > 0 else (-1 if direction[0] < 0 else 0)
    step_y = 1 if direction[1] > 0 else (-1 if direction[1] < 0 else 0)
    step_z = 1 if direction[2] > 0 else (-1 if direction[2] < 0 else 0)

    # tMax: 到下一体素边界的参数距离
    if step_x != 0:
        next_x = (ix + 1) if step_x > 0 else ix
        t_max_x = (next_x * res + origin[0] - start[0]) / direction[0]
        t_delta_x = res / abs(direction[0])
    else:
        t_max_x = float("inf")
        t_delta_x = float("inf")

    if step_y != 0:
        next_y = (iy + 1) if step_y > 0 else iy
        t_max_y = (next_y * res + origin[1] - start[1]) / direction[1]
        t_delta_y = res / abs(direction[1])
    else:
        t_max_y = float("inf")
        t_delta_y = float("inf")

    if step_z != 0:
        next_z = (iz + 1) if step_z > 0 else iz
        t_max_z = (next_z * res + origin[2] - start[2]) / direction[2]
        t_delta_z = res / abs(direction[2])
    else:
        t_max_z = float("inf")
        t_delta_z = float("inf")

    dist = 0.0

    while dist < max_dist:
        # 检查当前体素
        if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
            if occ[ix, iy, iz]:
                hit = origin + (np.array([ix, iy, iz], dtype=np.float64) + 0.5) * res
                return hit, dist

        # 步进
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                dist = t_max_x
                if dist >= max_dist:
                    break
                ix += step_x
                t_max_x += t_delta_x
            else:
                dist = t_max_z
                if dist >= max_dist:
                    break
                iz += step_z
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                dist = t_max_y
                if dist >= max_dist:
                    break
                iy += step_y
                t_max_y += t_delta_y
            else:
                dist = t_max_z
                if dist >= max_dist:
                    break
                iz += step_z
                t_max_z += t_delta_z

    return None, float("inf")


def is_point_safe(pos, grid_ctx, labels_data, ignore_ins_id=None, clearance_voxels=2):
    """判断点是否位于可飞自由空间.

    安全检查包含两层:
    0. 点必须在栅格范围内。
    1. 点不在任何 label bbox 内 (可选跳过指定 ins_id)。
    2. 点周围 clearance_voxels 邻域内不存在膨胀栅格。
    """

    occ_inf = grid_ctx["occ_inflated"]
    dims = grid_ctx["dims"]
    c = clearance_voxels

    # 0. 必须在栅格范围内
    ix, iy, iz = world_to_grid(pos, grid_ctx)
    if ix is None:
        return False

    # 1. 不在任何 labels bbox 内
    for items in labels_data.values():
        for item in items:
            if ignore_ins_id is not None and item["ins_id"] == ignore_ins_id:
                continue
            if check_bbox_inside(pos, item["bbox"], dimension="3D"):
                return False

    # 2. 邻域范围内不存在膨胀栅格 (防止 optimizer 将原始目标点偏移)
    x0, x1 = max(0, ix - c), min(dims[0] - 1, ix + c)
    y0, y1 = max(0, iy - c), min(dims[1] - 1, iy + c)
    z0, z1 = max(0, iz - c), min(dims[2] - 1, iz + c)
    if np.any(occ_inf[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1]):
        return False

    return True


#
# Floor Plan
#


def plot_floor_plan(labels_data, highlighted_ids=None):
    # 绘制 2D 语义平面图, 保存为临时 pickle 供后续叠图使用

    fig, ax = plt.subplots(figsize=(16, 10))
    highlighted_ids = set(highlighted_ids) if highlighted_ids else set()

    for label, items in labels_data.items():
        for idx, item in enumerate(items):
            bbox = item["bbox"]
            ins_id = item["ins_id"]

            if len(bbox) >= 4:
                bottom_x = [bbox[i]["x"] for i in range(4)]
                bottom_y = [bbox[i]["y"] for i in range(4)]

                center_x = sum(bottom_x) / 4
                center_y = sum(bottom_y) / 4

                # 按角度排序，确保多边形正确闭合
                angles = [np.arctan2(bottom_y[i] - center_y, bottom_x[i] - center_x) for i in range(4)]
                sorted_indices = np.argsort(angles)

                sorted_x = [bottom_x[i] for i in sorted_indices]
                sorted_y = [bottom_y[i] for i in sorted_indices]

                vertices = list(zip(sorted_x, sorted_y))

                items_polygon = Polygon(
                    vertices,
                    closed=True,
                    facecolor="none",
                    edgecolor="black",
                    linewidth=1.5,
                    alpha=1,
                    zorder=300,
                )
                ax.add_patch(items_polygon)

                label_text_color = "red" if ins_id in highlighted_ids else "black"
                ax.text(
                    center_x,
                    center_y,
                    f"{label}",
                    color=label_text_color,
                    fontsize=6,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=300,
                )

    ax.set_xlabel("X axis")
    ax.set_ylabel("Y axis")
    ax.grid(True, alpha=1)
    ax.set_aspect("equal", adjustable="box")

    tmp = tempfile.NamedTemporaryFile(suffix=".pickle", delete=False)
    tmp.close()
    with open(tmp.name, "wb") as file:
        pickle.dump(fig, file)

    plt.close(fig)
    return tmp.name
