#!/usr/bin/env python3

import copy
import json
import math
import os
import pickle
import random
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

DEFAULT_START_STRIDE = 2  # 起点候选池采样步长 (1=全采样)
DEFAULT_HEIGHT_RANGE = [1.0, 2.0]  # 飞行高度区间 (m)

DEFAULT_NEIGHBOR_CHECK = 1  # 可视性射线邻域检查半径
DEFAULT_COVER_3D_THR = 0.6  # 3D 重叠去重阈值
DEFAULT_COVER_2D_THR = 0.9  # 2D 重叠去重阈值

#
# Occ GridMap
#


def read_occ_file(occ_path):
    # 读取 .occ 文件 (44B header + uint8 体素数据)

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


def load_occ_grid(scene_path):
    # 加载原始与预膨胀占用栅格, 返回 grid_ctx 字典

    output_dir = os.path.join(scene_path, "output")
    occ_path = os.path.join(output_dir, "3dgs.occ")
    inflated_path = os.path.join(output_dir, "3dgs_inflated.occ")

    if not os.path.exists(occ_path) or not os.path.exists(inflated_path):
        st_tools = os.path.join(os.path.dirname(__file__), "..", "splat-transform_tools")
        sys.path.insert(0, st_tools)
        try:
            from voxel_octree import convert as octree_to_occ
        except ImportError as e:
            print(f"错误: 无法导入 voxel_octree ({e}), 且 .occ 不存在: {occ_path}")
            sys.exit(1)
        try:
            print("3dgs.occ / 3dgs_inflated.occ 不存在, 正在从八叉树生成...")
            os.makedirs(output_dir, exist_ok=True)
            octree_to_occ(output_dir, resolution=0.1, base="3dgs")
        except Exception as e:
            print(f"错误: 从八叉树生成 .occ 失败: {e}")
            sys.exit(1)

    occ, origin, resolution, dims = read_occ_file(occ_path)
    occ_inflated, _, _, _ = read_occ_file(inflated_path)

    return {
        "occ": occ,
        "occ_inflated": occ_inflated,
        "origin": origin,
        "resolution": resolution,
        "dims": dims,
    }


def world_to_grid(point, grid_ctx, dimension="3D"):
    # 世界坐标 → 体素栅格索引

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


def trace_ray_3d(start, direction, max_dist, grid_ctx, neighbor_check=1):
    # 3D DDA (Amanatides & Woo) 体素遍历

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
            return start.copy(), 0.0
        return None, float("inf")

    ix = int(np.floor((start[0] - origin[0]) / res))
    iy = int(np.floor((start[1] - origin[1]) / res))
    iz = int(np.floor((start[2] - origin[2]) / res))

    step_x = 1 if direction[0] > 0 else (-1 if direction[0] < 0 else 0)
    step_y = 1 if direction[1] > 0 else (-1 if direction[1] < 0 else 0)
    step_z = 1 if direction[2] > 0 else (-1 if direction[2] < 0 else 0)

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
    r = neighbor_check
    while dist < max_dist:
        if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
            x0, x1 = max(0, ix - r), min(nx - 1, ix + r)
            y0, y1 = max(0, iy - r), min(ny - 1, iy + r)
            z0, z1 = max(0, iz - r), min(nz - 1, iz + r)
            if np.any(occ[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1]):
                return start + direction * dist, dist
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


def sample_start_position(grid_ctx, labels_data):
    # 两阶段初始位置生成: 首次构建候选池, 后续顺序取用直至耗尽

    height_range = DEFAULT_HEIGHT_RANGE
    stride = DEFAULT_START_STRIDE

    pool_key = "start_pool"

    # 阶段 A：构建候选池 (仅首次)
    if pool_key not in grid_ctx:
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

        # 预提取所有 label bbox 的 2D 范围 + 并集边界 (条件 3 查询 + 条件 4 约束)
        label_bboxes_2d = []
        xmin_all, xmax_all = float("inf"), float("-inf")
        ymin_all, ymax_all = float("inf"), float("-inf")
        for items in labels_data.values():
            for item in items:
                xc, yc, _ = get_bbox_coords(item["bbox"])
                bxmin, bxmax = min(xc), max(xc)
                bymin, bymax = min(yc), max(yc)
                label_bboxes_2d.append((bxmin, bxmax, bymin, bymax))
                xmin_all = min(xmin_all, bxmin)
                xmax_all = max(xmax_all, bxmax)
                ymin_all = min(ymin_all, bymin)
                ymax_all = max(ymax_all, bymax)

        pool = []
        s = stride
        for iz in range(iz_min, iz_max + 1):
            zw = origin[2] + (iz + 0.5) * res

            for ix in range(0, nx, s):
                wx = origin[0] + (ix + 0.5) * res

                # 条件 4 X 分量: 在 label bbox 2D 并集内
                if not (xmin_all <= wx <= xmax_all):
                    continue

                for iy in range(0, ny, s):
                    # 条件 1: 膨胀栅格中该体素自由
                    if occ_inf[ix, iy, iz]:
                        continue

                    # 条件 2: 下方存在支撑面 (不悬空 > 3m)
                    wy = origin[1] + (iy + 0.5) * res
                    if not check_ground_below([wx, wy, zw], grid_ctx):
                        continue

                    # 条件 4 Y 分量: label 并集内
                    if not (ymin_all <= wy <= ymax_all):
                        continue

                    # 条件 3: 不在任何 label bbox 内 (2D)
                    in_bbox = False
                    for bxmin, bxmax, bymin, bymax in label_bboxes_2d:
                        if bxmin <= wx <= bxmax and bymin <= wy <= bymax:
                            in_bbox = True
                            break
                    if in_bbox:
                        continue

                    pool.append([wx, wy, zw])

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


def check_item_visibility(cur_pos, next_item, grid_ctx, neighbor_check=1):
    # 物体可视性判断:
    # - 从 cur_pos 射向目标 bbox 的 9 个采样点 (1 个中心 + 8 个顶点)
    # - 只要有一条射线无遮挡 (含命中目标自身), 即判可见

    bbox = next_item["bbox"]
    x_coords, y_coords, z_coords = get_bbox_coords(bbox)
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    z_min, z_max = min(z_coords), max(z_coords)
    cx, cy, cz = get_bbox_center(bbox)

    # 9 射线: bbox 中心 + 8 个顶点, 任意一条通过即判可见
    samples = [
        [cx, cy, cz],
        [x_min, y_min, z_min],
        [x_min, y_min, z_max],
        [x_min, y_max, z_min],
        [x_min, y_max, z_max],
        [x_max, y_min, z_min],
        [x_max, y_min, z_max],
        [x_max, y_max, z_min],
        [x_max, y_max, z_max],
    ]

    origin = np.array(cur_pos, dtype=np.float64)
    for sample in samples:
        ray_vec = np.array(sample) - origin
        ray_len = float(np.linalg.norm(ray_vec))
        if ray_len < 1e-6:
            return True
        ray_dir = ray_vec / ray_len

        hit_xyz, hit_dist = trace_ray_3d(origin, ray_dir, ray_len, grid_ctx, neighbor_check)

        if hit_xyz is None:
            return True
        if hit_dist >= ray_len:
            return True
        if check_bbox_inside(hit_xyz, bbox, dimension="3D"):
            return True

    return False


def check_point_visibility(cur_pos, target_pos, grid_ctx, neighbor_check=1):
    # 点对点可视性判断:
    # - 从 cur_pos 射向 target_pos 的单条连线射线
    # - 射线中途无占用遮挡即判可见

    origin = np.array(cur_pos, dtype=np.float64)
    ray_vec = np.array(target_pos, dtype=np.float64) - origin
    ray_len = float(np.linalg.norm(ray_vec))
    if ray_len < 1e-6:
        return True
    ray_dir = ray_vec / ray_len

    hit_xyz, hit_dist = trace_ray_3d(origin, ray_dir, ray_len, grid_ctx, neighbor_check)

    if hit_xyz is None:
        return True
    if hit_dist >= ray_len:
        return True

    return False


def is_point_safe(pos, other_bboxes, grid_ctx, clearance_voxels=1):
    # 检查点是否位于可飞自由空间 (使用预提取的 bbox 范围)

    occ_inf = grid_ctx["occ_inflated"]
    dims = grid_ctx["dims"]
    c = clearance_voxels

    ix, iy, iz = world_to_grid(pos, grid_ctx)
    if ix is None:
        return False

    # bbox 碰撞 (预提取范围, 纯数值比较)
    px, py, pz = pos
    eps = 1e-6
    for b in other_bboxes:
        if (
            b["xmin"] - eps <= px <= b["xmax"] + eps
            and b["ymin"] - eps <= py <= b["ymax"] + eps
            and b["zmin"] - eps <= pz <= b["zmax"] + eps
        ):
            return False

    # 膨胀栅格
    x0, x1 = max(0, ix - c), min(dims[0] - 1, ix + c)
    y0, y1 = max(0, iy - c), min(dims[1] - 1, iy + c)
    z0, z1 = max(0, iz - c), min(dims[2] - 1, iz + c)
    if np.any(occ_inf[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1]):
        return False

    return True


def is_disturb_zone_safe(pos, disturb, other_bboxes, grid_ctx):
    # 检查扰动容差区域是否安全

    dx, dy, dz = disturb[0], disturb[1], disturb[2]
    corners = [
        [pos[0] + dx, pos[1] + dy, pos[2] + dz],
        [pos[0] + dx, pos[1] + dy, pos[2] - dz],
        [pos[0] + dx, pos[1] - dy, pos[2] + dz],
        [pos[0] + dx, pos[1] - dy, pos[2] - dz],
        [pos[0] - dx, pos[1] + dy, pos[2] + dz],
        [pos[0] - dx, pos[1] + dy, pos[2] - dz],
        [pos[0] - dx, pos[1] - dy, pos[2] + dz],
        [pos[0] - dx, pos[1] - dy, pos[2] - dz],
    ]
    for corner in corners:
        if not is_point_safe(corner, other_bboxes, grid_ctx):
            return False
    return True


def check_ground_below(pos, grid_ctx, max_gap=3.0):
    # 检查目标点下方是否存在支撑面 (不悬空超过 max_gap 米)

    ix, iy, iz = world_to_grid(pos, grid_ctx)
    if ix is None:
        return False

    occ_inf = grid_ctx["occ_inflated"]
    origin = grid_ctx["origin"]
    res = grid_ctx["resolution"]

    # 向下扫描找最近的障碍体素
    for iz2 in range(iz - 1, -1, -1):
        if occ_inf[ix, iy, iz2]:
            floor_z = origin[2] + (iz2 + 0.5) * res
            if abs(pos[2] - floor_z) > max_gap:
                return False
            return True

    return False


#
# Labels
#


def read_labels_data(labels_json):
    # 读取 labels.json, 返回 {label: [{ins_id, bbox}, ...]}

    with open(labels_json, "r", encoding="utf-8") as file:
        labels = json.load(file)

    label_data = {}
    for item in labels:
        if "label" in item and "bounding_box" in item:
            label = item["label"]
            label = str(label).strip().lower()
            label = re.sub(r"[_\s]+", " ", label)

            ins_id = item.get("ins_id", "N/A")
            bbox = item["bounding_box"]

            if label not in label_data:
                label_data[label] = []
            label_data[label].append({"ins_id": ins_id, "bbox": bbox})

    return label_data


def load_banned_labels():
    # 从 banned_labels.txt 读取禁用标签列表
    cfg_path = os.path.join(os.path.dirname(__file__), "config", "banned_labels.txt")
    labels = []
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    labels.append(line.lower())
    return tuple(labels)


def extract_bbox_ranges(labels_data):
    # 预提取所有 bbox 范围
    result = []
    for items in labels_data.values():
        for it in items:
            xc, yc, zc = get_bbox_coords(it["bbox"])
            result.append(
                {
                    "xmin": min(xc),
                    "xmax": max(xc),
                    "ymin": min(yc),
                    "ymax": max(yc),
                    "zmin": min(zc),
                    "zmax": max(zc),
                    "ins_id": it["ins_id"],
                }
            )
    return result


def clean_labels_data(labels_data):
    # 清洗标签数据
    # raw labels: 仅移除禁用标签, 供生成端使用
    # viz labels: 完整过滤，供可视化使用

    banned = load_banned_labels()

    raw = copy.deepcopy(labels_data)
    for label in banned:
        raw.pop(label, None)

    cleaned = copy.deepcopy(labels_data)

    # 禁用标签
    for label in banned:
        cleaned.pop(label, None)

    # 3D 重叠计算函数
    def cover_ratio_3d(bbox1, bbox2):
        xs1, ys1, zs1 = get_bbox_coords(bbox1)
        xs2, ys2, zs2 = get_bbox_coords(bbox2)

        inter_x1, inter_x2 = max(min(xs1), min(xs2)), min(max(xs1), max(xs2))
        inter_y1, inter_y2 = max(min(ys1), min(ys2)), min(max(ys1), max(ys2))
        inter_z1, inter_z2 = max(min(zs1), min(zs2)), min(max(zs1), max(zs2))

        if inter_x1 >= inter_x2 or inter_y1 >= inter_y2 or inter_z1 >= inter_z2:
            return 0.0

        inter_vol = (inter_x2 - inter_x1) * (inter_y2 - inter_y1) * (inter_z2 - inter_z1)
        vol1 = (max(xs1) - min(xs1)) * (max(ys1) - min(ys1)) * (max(zs1) - min(zs1))
        vol2 = (max(xs2) - min(xs2)) * (max(ys2) - min(ys2)) * (max(zs2) - min(zs2))

        if vol1 <= 0 or vol2 <= 0:
            return 0.0
        return max(inter_vol / vol1, inter_vol / vol2)

    # 2D 重叠计算函数
    def cover_ratio_2d(bbox1, bbox2):
        xs1, ys1, _ = get_bbox_coords(bbox1)
        xs2, ys2, _ = get_bbox_coords(bbox2)

        inter_x1, inter_x2 = max(min(xs1), min(xs2)), min(max(xs1), max(xs2))
        inter_y1, inter_y2 = max(min(ys1), min(ys2)), min(max(ys1), max(ys2))

        if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
            return 0.0

        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area1 = (max(xs1) - min(xs1)) * (max(ys1) - min(ys1))
        area2 = (max(xs2) - min(xs2)) * (max(ys2) - min(ys2))

        if area1 <= 0 or area2 <= 0:
            return 0.0
        return max(inter_area / area1, inter_area / area2)

    # 贪心去重: 按 vol 降序, 重叠超阈值时保留大的
    def dedup_by_cover(items, cover_fn, thr):
        sorted_items = sorted(items, key=lambda x: x["vol"], reverse=True)
        kept = []
        for cur in sorted_items:
            cur_vol = cur["vol"]
            should_add, to_remove = True, []
            for i, k in enumerate(kept):
                if cover_fn(k["item"]["bbox"], cur["item"]["bbox"]) > thr:
                    if cur_vol > k["vol"]:
                        to_remove.append(i)
                    else:
                        should_add = False
                        break
            if should_add:
                for i in sorted(to_remove, reverse=True):
                    kept.pop(i)
                kept.append(cur)
        return kept

    # 构建初始 item 列表 (含 vol)
    all_items = []
    for label, items in cleaned.items():
        for item in items:
            xs, ys, zs = get_bbox_coords(item["bbox"])
            vol = (max(xs) - min(xs)) * (max(ys) - min(ys)) * (max(zs) - min(zs))
            all_items.append({"label": label, "item": item, "vol": vol})

    # 3D & 2D 去重
    kept = dedup_by_cover(all_items, cover_ratio_3d, DEFAULT_COVER_3D_THR)
    kept = dedup_by_cover(kept, cover_ratio_2d, DEFAULT_COVER_2D_THR)
    viz = {}
    for item in kept:
        label = item["label"]
        viz.setdefault(label, []).append(item["item"])
    return raw, viz


def merge_labels(viz_labels, raw_labels, selected_ids):
    # 将 raw_labels 中被选中的物体合并到 viz_labels, 供可视化使用
    merged = copy.deepcopy(viz_labels)
    all_ids = {k["ins_id"] for items in merged.values() for k in items}
    for label, items in raw_labels.items():
        for item in items:
            if item["ins_id"] in selected_ids and item["ins_id"] not in all_ids:
                merged.setdefault(label, []).append(item)
                all_ids.add(item["ins_id"])
    return merged


def get_bbox_coords(bbox):
    # 从 bbox 顶点列表中提取 x/y/z 坐标
    return [
        [point["x"] for point in bbox],
        [point["y"] for point in bbox],
        [point["z"] for point in bbox],
    ]


def get_bbox_center(bbox):
    # 计算 bbox 几何中心
    if not bbox or len(bbox) < 4:
        return 0, 0, 0
    xs = [p["x"] for p in bbox]
    ys = [p["y"] for p in bbox]
    if "z" in bbox[0]:
        zs = [p["z"] for p in bbox]
        return sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)
    return sum(xs) / len(xs), sum(ys) / len(ys), 1.0


def calc_disturb(item, base_ratio=0.10, min_d=0.10, max_d=0.20):
    # 按物体 2D bbox 对角线动态计算扰动范围
    xs, ys, _ = get_bbox_coords(item["bbox"])
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    d = float(np.clip(math.sqrt(w**2 + h**2) * base_ratio, min_d, max_d))
    return [round(d, 3), round(d, 3), 0.0]


def check_bbox_inside(point, bbox, dimension="3D"):
    # 检查点是否位于 bbox 内
    x_coords, y_coords, z_coords = get_bbox_coords(bbox)
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    min_z, max_z = min(z_coords), max(z_coords)
    epsilon = 1e-6
    px, py, pz = point
    inside_x = min_x - epsilon <= px <= max_x + epsilon
    inside_y = min_y - epsilon <= py <= max_y + epsilon
    if dimension == "2D":
        return inside_x and inside_y
    inside_z = min_z - epsilon <= pz <= max_z + epsilon
    return inside_x and inside_y and inside_z if dimension == "3D" else False


def is_inside_any_bbox(pos, bboxes):
    # 检查点是否落在任意预提取 bbox 范围内
    px, py, pz = pos
    eps = 1e-6
    for b in bboxes:
        if (
            b["xmin"] - eps <= px <= b["xmax"] + eps
            and b["ymin"] - eps <= py <= b["ymax"] + eps
            and b["zmin"] - eps <= pz <= b["zmax"] + eps
        ):
            return True
    return False


#
# Path
#


def interpolate_waypoints_line(vertices, spacing, closed=False):
    """沿折线逐段均匀插值 2D 航点"""

    if len(vertices) < 2 or spacing <= 0:
        return vertices

    # 1. 构建完整折线（闭环: v0 → v1 → ... → v0）
    if closed:
        polyline = list(vertices) + [vertices[0]]
    else:
        polyline = list(vertices)

    # 2. 计算每段弧长
    m = len(polyline)
    seg_lens = [0.0] * (m - 1)
    for i in range(m - 1):
        dx = polyline[i + 1][0] - polyline[i][0]
        dy = polyline[i + 1][1] - polyline[i][1]
        seg_lens[i] = math.sqrt(dx * dx + dy * dy)

    # 3. 逐段均匀插值（首段含起点，后续段跳过起点避免重复顶点）
    result = []
    for i in range(m - 1):
        seg_len = seg_lens[i]
        if seg_len < 1e-9:
            continue
        n_seg = max(2, int(round(seg_len / spacing)))
        start_k = 0 if i == 0 else 1
        for k in range(start_k, n_seg + 1):
            t = k / n_seg
            x = polyline[i][0] + t * (polyline[i + 1][0] - polyline[i][0])
            y = polyline[i][1] + t * (polyline[i + 1][1] - polyline[i][1])
            result.append((x, y))

    return result


def interpolate_waypoints_curve(vertices, cx, cy, r, angle, pattern_type, spacing):
    """在控制顶点之间的弧段上做曲线插值 (C/S 形专用, 顶点须在真实曲线上)"""
    if len(vertices) < 2:
        return vertices

    result = [vertices[0]]

    if pattern_type == "c":
        # 所有顶点在同一个圆上: 中心 (cx, cy), 半径 r
        for i in range(len(vertices) - 1):
            x1, y1 = vertices[i]
            x2, y2 = vertices[i + 1]
            a1 = math.atan2(y1 - cy, x1 - cx)
            a2 = math.atan2(y2 - cy, x2 - cx)
            # C 形顺时针: 确保 a1 > a2
            if a1 < a2:
                a1 += 2 * math.pi
            da = a1 - a2
            arc_len = r * da
            if arc_len < 1e-9:
                continue
            n_seg = max(2, int(round(arc_len / spacing)))
            for k in range(1, n_seg + 1):
                a = a1 - (k / n_seg) * da
                result.append((cx + r * math.cos(a), cy + r * math.sin(a)))

    elif pattern_type == "s":
        # 两个半圆弧: 上弧中心 (cu_x, cu_y), 下弧中心 (cl_x, cl_y)
        cu_x = cx - r * math.cos(angle)
        cu_y = cy - r * math.sin(angle)
        cl_x = cx + r * math.cos(angle)
        cl_y = cy + r * math.sin(angle)
        r2 = r * r
        eps = 1e-6

        for i in range(len(vertices) - 1):
            x1, y1 = vertices[i]
            x2, y2 = vertices[i + 1]

            du1 = (x1 - cu_x) ** 2 + (y1 - cu_y) ** 2
            dl1 = (x1 - cl_x) ** 2 + (y1 - cl_y) ** 2
            du2 = (x2 - cu_x) ** 2 + (y2 - cu_y) ** 2
            dl2 = (x2 - cl_x) ** 2 + (y2 - cl_y) ** 2

            on_upper = (du1 <= dl1 and du2 <= dl2) or (abs(du1 - r2) < eps and abs(du2 - r2) < eps)
            on_lower = (dl1 <= du1 and dl2 <= du2) or (abs(dl1 - r2) < eps and abs(dl2 - r2) < eps)

            if on_upper:
                cx_c, cy_c = cu_x, cu_y
                a1 = math.atan2(y1 - cy_c, x1 - cx_c)
                a2 = math.atan2(y2 - cy_c, x2 - cx_c)
                # 上弧顺时针: 角度递减
                if a1 < a2:
                    a1 += 2 * math.pi
                da = a1 - a2
                is_upper = True
            elif on_lower:
                cx_c, cy_c = cl_x, cl_y
                a1 = math.atan2(y1 - cy_c, x1 - cx_c)
                a2 = math.atan2(y2 - cy_c, x2 - cx_c)
                # 下弧顺时针: 角度递增 (跨越 ±π 边界)
                if a2 < a1:
                    a2 += 2 * math.pi
                da = a2 - a1
                is_upper = False
            else:
                # 真正的跨弧段 (不应出现): 直线插值兜底
                dx, dy = x2 - x1, y2 - y1
                seg_len = math.hypot(dx, dy)
                if seg_len < 1e-9:
                    continue
                n_seg = max(2, int(round(seg_len / spacing)))
                for k in range(1, n_seg + 1):
                    t = k / n_seg
                    result.append((x1 + t * dx, y1 + t * dy))
                continue

            arc_len = r * da
            if arc_len < 1e-9:
                continue
            n_seg = max(2, int(round(arc_len / spacing)))
            if is_upper:
                for k in range(1, n_seg + 1):
                    a = a1 - (k / n_seg) * da
                    result.append((cx_c + r * math.cos(a), cy_c + r * math.sin(a)))
            else:
                for k in range(1, n_seg + 1):
                    a = a1 + (k / n_seg) * da
                    result.append((cx_c + r * math.cos(a), cy_c + r * math.sin(a)))

    return result


def build_height_levels(height_step=0.05, height_range=None, start_z=None):
    """生成 z 高度扫描序列 (起点高度 → 上 → 下)"""
    if height_range is None:
        height_range = DEFAULT_HEIGHT_RANGE
    z_min, z_max = height_range
    if start_z is None:
        start_z = (z_min + z_max) / 2.0
    z_levels = []
    z = start_z
    while z <= z_max + 1e-9:
        z_levels.append(z)
        z = round(z + height_step, 10)
    z = round(start_z - height_step, 10)
    while z >= z_min - 1e-9:
        z_levels.append(z)
        z = round(z - height_step, 10)
    return z_levels


def build_path(waypoints_2d, wz, all_bbox_ranges, grid_ctx, closed=True):
    """2D 航点 + z 高度 → 3D targets_path (含安全检查)"""
    start_wp = waypoints_2d[0]
    body_wps = waypoints_2d[1:]

    start_pos = [start_wp[0], start_wp[1], wz]

    # 起点安全检查
    if not check_ground_below(start_pos, grid_ctx):
        return None
    if not is_point_safe(start_pos, all_bbox_ranges, grid_ctx):
        return None
    if not is_disturb_zone_safe(start_pos, [0.20, 0.20, 0.0], all_bbox_ranges, grid_ctx):
        return None

    # 起点 yaw 指向下一个航点
    next_wp = body_wps[0]
    start_yaw = math.atan2(next_wp[1] - start_wp[1], next_wp[0] - start_wp[0])
    start_node = {"id": 0, "pos": start_pos, "yaw": start_yaw, "item": None}
    targets_path = [start_node]

    prev_pos = start_wp
    for wx, wy in body_wps:
        cur_pos = [wx, wy, wz]

        if not check_ground_below(cur_pos, grid_ctx):
            return None
        if not is_point_safe(cur_pos, all_bbox_ranges, grid_ctx):
            return None
        if not is_disturb_zone_safe(cur_pos, [0.20, 0.20, 0.0], all_bbox_ranges, grid_ctx):
            return None

        # 可视性检查
        prev_pos_3d = [prev_pos[0], prev_pos[1], wz]
        if not check_point_visibility(prev_pos_3d, cur_pos, grid_ctx, neighbor_check=DEFAULT_NEIGHBOR_CHECK):
            return None

        cur_yaw = math.atan2(wy - prev_pos[1], wx - prev_pos[0])
        node = {
            "id": len(targets_path),
            "pos": cur_pos,
            "yaw": cur_yaw,
            "disturb": [0.20, 0.20, 0.0],
        }
        targets_path.append(node)
        prev_pos = cur_pos

    if closed:
        # prev_pos 此时 = body_wps[-1] = start_wp, 用倒数第二个航点计算方向和可视性
        prev_wp = body_wps[-2]
        prev_pos_3d = [prev_wp[0], prev_wp[1], wz]
        start_pos_3d = [start_wp[0], start_wp[1], wz]
        if not check_point_visibility(prev_pos_3d, start_pos_3d, grid_ctx, neighbor_check=DEFAULT_NEIGHBOR_CHECK):
            return None

        cur_yaw = math.atan2(start_wp[1] - prev_wp[1], start_wp[0] - prev_wp[0])
        node = {
            "id": len(targets_path),
            "pos": [start_wp[0], start_wp[1], wz],
            "yaw": cur_yaw,
            "disturb": [0.20, 0.20, 0.0],
        }
        targets_path.append(node)

    if len(targets_path) < 3:
        return None

    return targets_path


#
# Misc
#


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
    return min_dist, max_dist


def render_floor_plan(labels_data, targets_path, scene_name, image_path, pickle_path, draw_yaw=True):
    # 绘制 floor plan 绘制

    highlighted_ids = {n["item"]["ins_id"] for n in targets_path if n.get("item")}
    fig, ax = plt.subplots(figsize=(16, 10))

    #
    # Phase 1: 底图 (bbox 多边形 + label 文字)
    #

    for label, items in labels_data.items():
        for item in items:
            bbox = item["bbox"]
            ins_id = item["ins_id"]
            if len(bbox) >= 4:
                # 取 z 最小的 4 个顶点作为底面 (不受标注顶点顺序影响)
                pts = [(p["x"], p["y"], p["z"]) for p in bbox]
                pts.sort(key=lambda p: p[2])
                bottom_pts = pts[:4]
                bottom_x = [p[0] for p in bottom_pts]
                bottom_y = [p[1] for p in bottom_pts]
                center_x = sum(bottom_x) / 4
                center_y = sum(bottom_y) / 4
                angles = [np.arctan2(bottom_y[i] - center_y, bottom_x[i] - center_x) for i in range(4)]
                indices = np.argsort(angles)
                sorted_x = [bottom_x[i] for i in indices]
                sorted_y = [bottom_y[i] for i in indices]
                is_hl = ins_id in highlighted_ids
                ax.add_patch(
                    Polygon(
                        list(zip(sorted_x, sorted_y)),
                        closed=True,
                        facecolor="none",
                        edgecolor="red" if is_hl else "black",
                        linewidth=1.5,
                        alpha=1,
                        zorder=300,
                    )
                )
                ax.text(
                    center_x,
                    center_y,
                    f"{label}",
                    color="red" if is_hl else "black",
                    fontsize=7 if is_hl else 6,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=301,
                )

    #
    # Phase 2: 路径叠层 (节点 + yaw 箭头 + 连线)
    #

    # Nodes
    for i, node in enumerate(targets_path):
        color = "red" if node["id"] == 0 else "green"
        label = "start" if node["id"] == 0 else "target"
        markersize = 8 if node["id"] == 0 else 6
        ax.plot(
            node["pos"][0],
            node["pos"][1],
            marker="o",
            color=color,
            markersize=markersize,
            linestyle="none",
            zorder=500,
            label=label,
        )

        # yaw
        if draw_yaw and "yaw" in node:
            cur_pos = np.array([node["pos"][0], node["pos"][1]])
            yaw_rad = node["yaw"]
            dir_vec = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])

            arrow = FancyArrowPatch(
                cur_pos,
                cur_pos + dir_vec * 0.5,
                arrowstyle="->",
                color="green",
                linewidth=1.5,
                linestyle="--",
                mutation_scale=12,
                zorder=501,
            )
            ax.add_patch(arrow)

    # Lines
    for i in range(len(targets_path) - 1):
        arrow = FancyArrowPatch(
            targets_path[i]["pos"],
            targets_path[i + 1]["pos"],
            arrowstyle="->",
            color="orange",
            linewidth=1.5,
            mutation_scale=12,
            zorder=500,
        )
        ax.add_patch(arrow)

    #
    # Phase 3: 目标标记 (仅当 targets_path 中有 item 时绘制)
    #

    seen_ids = set()
    for node in targets_path:
        if node["id"] == 0:
            continue
        item = node.get("item")
        if item is None:
            continue
        item_id = item["ins_id"]
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        cx_i, cy_i, _ = get_bbox_center(item["bbox"])
        t = np.linspace(0, 2 * np.pi, 100)
        ax.plot(
            cx_i + 0.8 * np.cos(t),
            cy_i + 0.5 * np.sin(t),
            color="red",
            linestyle="--",
            alpha=0.7,
            linewidth=1.5,
            zorder=499,
        )

    #
    # Phase 4: Plot Configuration
    #

    ax.set_xlabel("X axis")
    ax.set_ylabel("Y axis")
    ax.grid(True, alpha=1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(scene_name)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0)

    plt.savefig(image_path, dpi=300, bbox_inches="tight")
    with open(pickle_path, "wb") as f:
        pickle.dump(fig, f)
    plt.close(fig)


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


def targets_path_to_txt(path, group_id, center=None):
    # Targets Path → Tasks Text
    txt_content = [f"Group {group_id}"]

    if center is not None:
        txt_content.append(f"#C {center[0]:.3f} {center[1]:.3f} {center[2]:.3f}")

    txt_content.extend(path_to_txt_body(path))
    return "\n".join(txt_content)


def patterns_to_txt(results, group_id, pattern_types):
    #
    """多图案路径 → 任务文本 (含 #P 标记)"""
    txt_content = [f"Group {group_id}"]
    for pt in pattern_types:
        path = results[pt]
        txt_content.append(f"#P {pt}")
        txt_content.extend(path_to_txt_body(path))
    return "\n".join(txt_content)
