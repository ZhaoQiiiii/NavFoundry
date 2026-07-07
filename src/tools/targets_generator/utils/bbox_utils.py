#!/usr/bin/env python3

import math
import numpy as np


def get_bbox_coords(bbox):
    """从 bbox 顶点列表中提取 x/y/z 坐标.

    Args:
        bbox: [{"x":..., "y":..., "z":...}, ...]

    Returns:
        [x_coords, y_coords, z_coords] — 三个 list.
    """
    x_coords = [point["x"] for point in bbox]
    y_coords = [point["y"] for point in bbox]
    z_coords = [point["z"] for point in bbox]
    return [x_coords, y_coords, z_coords]


def get_bbox_center(bbox):
    """计算 bbox 几何中心.

    Args:
        bbox: [{"x":..., "y":..., "z":...}, ...] (3D 8 顶点或 2D 4 顶点)

    Returns:
        (center_x, center_y, center_z). 2D bbox 时 center_z 固定为 1.0.
    """
    if not bbox or len(bbox) < 4:
        return 0, 0, 0

    first_point = bbox[0]

    if "z" in first_point:  # 3D
        xs = [p["x"] for p in bbox]
        ys = [p["y"] for p in bbox]
        zs = [p["z"] for p in bbox]
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)
        center_z = sum(zs) / len(zs)
        return center_x, center_y, center_z

    else:  # 2D
        xs = [p["x"] for p in bbox]
        ys = [p["y"] for p in bbox]
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)
        center_z = 1.0
        return center_x, center_y, center_z


def check_bbox_inside(point, bbox, dimension="3D", margin=0.0):
    """检查点是否位于 bbox 内.

    Args:
        point:     [x, y, z]
        bbox:      [{"x":..., "y":..., "z":...}, ...]
        dimension: "2D" 仅 XY, "3D" 完整 XYZ (默认)
        margin:    向外扩张余量 (m)

    Returns:
        bool
    """
    x_coords, y_coords, z_coords = get_bbox_coords(bbox)
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    min_z, max_z = min(z_coords), max(z_coords)

    epsilon = 1e-6 + margin
    point_x, point_y, point_z = point
    inside_x = min_x - epsilon <= point_x <= max_x + epsilon
    inside_y = min_y - epsilon <= point_y <= max_y + epsilon
    inside_z = min_z - epsilon <= point_z <= max_z + epsilon

    if dimension == "2D":
        return inside_x and inside_y
    elif dimension == "3D":
        return inside_x and inside_y and inside_z
    else:
        return False


def calc_disturb(item, base_ratio=0.10, min_d=0.10, max_d=0.35):
    """按物体 2D bbox 对角线动态计算扰动范围.

    大物体扰动大，小物体扰动小。
    返回 [dx, dy, 0.0], dx/dy 为同值 (等方向扰动)。
    """
    xs, ys, _ = get_bbox_coords(item["bbox"])
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    diag = math.sqrt(w**2 + h**2)
    d = float(np.clip(diag * base_ratio, min_d, max_d))
    return [round(d, 3), round(d, 3), 0.0]
