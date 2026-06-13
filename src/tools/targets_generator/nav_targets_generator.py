#!/usr/bin/env python3

import copy
import json
import math
import os
import pickle
import random
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.patches import FancyArrowPatch, Polygon

volume_thr = [0.1, 20]  # 体积阈值
flat_thr = 0.1  # 扁平度阈值
height_thr = [0.2, 2.0]  # 高度阈值
cover_thr = 0.75  # 重叠面积比例阈值
banned_labels = ["house"]  # 禁止出现的标签

dist_thr = [2.0, 10.0]  # 相邻目标点之间的距离阈值
disturb_pos = [0.2, 0.2, 0.0]  # 目标点位置扰动值

# Mesh 相关参数
drone_height = 1.50  # 无人机相对地面高度 (m)
start_min_sep = 3.0  # 跨任务组起点最小间隔 (m)
start_clearance = 0.4  # 起点水平方向最小间隙 (m)
visibility_margin = 0.1  # 可视性判定的 bbox 扩张余量 (m)

# 墙体截面提取参数 (B 抬高切面 → C 竖直连续性 → A bbox 掩膜)
wall_slice_bottom = 0.4  # 切面带相对地面的下偏移 (m)
wall_slice_top = 0.2  # 切面带相对天花板的上偏移 (m)
wall_slice_num = 5  # 切面层数
wall_grid_res = 0.1  # 占用网格分辨率 (m)
wall_continuity = 0.8  # 墙格子连续性比例阈值 (出现在 ≥80% 层视为墙)
wall_keep_ratio = 0.5  # 折线保留阈值 (≥50% 点落在墙格子且非家具)


#
# Main Func
#


def read_labels_data(labels_json):
    # Convert labels json to labels data

    with open(labels_json, "r", encoding="utf-8") as file:
        labels = json.load(file)

    label_data = {}
    for item in labels:
        if "label" in item and "bounding_box" in item:
            label = item["label"]
            label = str(label).strip().lower()  # 去除多余空格，统一小写
            label = label.replace("_", " ").replace(
                "  ", " "
            )  # 替换下划线和多余空格为单个空格

            ins_id = item.get("ins_id", "N/A")
            bbox = item["bounding_box"]

            if label not in label_data:  # Necessary!
                label_data[label] = []

            label_data[label].append({"ins_id": ins_id, "bbox": bbox})

    return label_data


def load_mesh(ply_file):
    # 加载碰撞 mesh (二进制 PLY)，构建射线求交器 (优先 embree 加速)

    meshes = trimesh.load(ply_file, process=False)

    # trimesh.load 可能返回 Scene，统一转为单一 Trimesh
    if isinstance(meshes, trimesh.Scene):
        meshes = trimesh.util.concatenate(
            [g for g in meshes.geometry.values() if isinstance(g, trimesh.Trimesh)]
        )

    if meshes is None or len(meshes.faces) == 0:
        return None, None

    try:
        intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(meshes)
        print("使用 embree 加速射线检测")
    except BaseException:
        intersector = trimesh.ray.ray_triangle.RayMeshIntersector(meshes)
        print("embree 不可用，使用三角求交器")

    return meshes, intersector


def check_mesh_alignment(meshes, labels_data):
    # 对齐自检: mesh 与 labels.json 的 XY 包围盒是否重叠

    xs, ys = [], []
    for items in labels_data.values():
        for item in items:
            x_coords, y_coords, _ = get_bbox_coords(item["bbox"])
            xs.extend(x_coords)
            ys.extend(y_coords)
    if not xs:
        return True

    mb = meshes.bounds
    overlap_x = min(mb[1, 0], max(xs)) - max(mb[0, 0], min(xs))
    overlap_y = min(mb[1, 1], max(ys)) - max(mb[0, 1], min(ys))
    return overlap_x > 0 and overlap_y > 0


def clean_labels_data(labels_data, meshes, intersector):
    # 基于 mesh 过滤无效 item，并消除重叠过大的 item

    cleaned_labels_data = copy.deepcopy(labels_data)
    mb = meshes.bounds
    z_high = float(mb[1][2]) + 5.0

    #
    # 1、剔除无效 items
    #

    for label, items in list(cleaned_labels_data.items()):
        valid_items = []
        for item in items:
            bbox = item["bbox"]

            x_coords, y_coords, z_coords = get_bbox_coords(bbox)
            x_center, y_center, z_center = get_bbox_center(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            size_z = max(z_coords) - min(z_coords)

            volume = size_x * size_y * size_z
            mean_z = np.mean(z_coords)

            if volume < volume_thr[0] or volume > volume_thr[1]:  # 体积
                continue

            if size_x < flat_thr or size_y < flat_thr or size_z < flat_thr:  # 扁平度
                continue

            if mean_z < height_thr[0] or mean_z > height_thr[1]:  # 高度
                continue

            if label in banned_labels:  # 禁止出现
                continue

            # 中心位于 mesh footprint 内 (AABB 快速判断)
            if not (
                mb[0][0] <= x_center <= mb[1][0] and mb[0][1] <= y_center <= mb[1][1]
            ):
                continue

            # 中心下方存在地面 (一条向下射线命中场景几何)
            locations, _, _ = intersector.intersects_location(
                ray_origins=[[x_center, y_center, z_high]],
                ray_directions=[[0.0, 0.0, -1.0]],
            )
            if len(locations) == 0:
                continue

            valid_items.append(item)

        if valid_items:
            cleaned_labels_data[label] = valid_items
        else:
            del cleaned_labels_data[label]

    #
    # 2、消除重叠面积过大 items
    #

    # 将所有 items 铺开，并按照 area 从大到小排序
    sorted_items = []
    for label, items in cleaned_labels_data.items():
        for item in items:
            bbox = item["bbox"]
            x_coords, y_coords, z_coords = get_bbox_coords(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            area = size_x * size_y
            sorted_items.append({"label": label, "item": item, "area": area})
    sorted_items.sort(key=lambda x: x["area"], reverse=True)

    def compute_max_cover_ratio(bbox1, bbox2):
        xs1, ys1, zs1 = get_bbox_coords(bbox1)
        x1_min, x1_max = min(xs1), max(xs1)
        y1_min, y1_max = min(ys1), max(ys1)

        xs2, ys2, zs2 = get_bbox_coords(bbox2)
        x2_min, x2_max = min(xs2), max(xs2)
        y2_min, y2_max = min(ys2), max(ys2)

        inter_x1 = max(x1_min, x2_min)
        inter_y1 = max(y1_min, y2_min)
        inter_x2 = min(x1_max, x2_max)
        inter_y2 = min(y1_max, y2_max)

        if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
            return 0.0

        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)

        ratio1 = inter_area / area1 if area1 > 0 else 0.0
        ratio2 = inter_area / area2 if area2 > 0 else 0.0
        return max(ratio1, ratio2)

    kept_items = []
    for cur_item in sorted_items:
        cur_bbox = cur_item["item"]["bbox"]
        cur_area = cur_item["area"]

        should_add = True
        indices_to_remove = []

        for i, kept_item in enumerate(kept_items):
            kept_bbox = kept_item["item"]["bbox"]
            kept_area = kept_item["area"]

            max_cover_ratio = compute_max_cover_ratio(kept_bbox, cur_bbox)

            if max_cover_ratio > cover_thr:
                if cur_area > kept_area:
                    indices_to_remove.append(i)
                else:
                    should_add = False
                    break

        if should_add:
            for i in sorted(indices_to_remove, reverse=True):
                kept_items.pop(i)
            kept_items.append(cur_item)

    kept_items.sort(key=lambda x: x["area"], reverse=True)

    cleaned_labels_data = {}
    for item in kept_items:
        label = item["label"]
        if label not in cleaned_labels_data:
            cleaned_labels_data[label] = []
        cleaned_labels_data[label].append(item["item"])

    return cleaned_labels_data


def sample_start_position(
    meshes, intersector, labels_data, existing_starts=None, max_attempts=500
):
    # 基于 mesh 射线采样安全的初始位置
    # 起点固定在飞行高度 drone_height (与目标点 z 一致)，要求下方有支撑地面、
    # 水平方向有间隙、不落在任何 item bbox 内

    if existing_starts is None:
        existing_starts = []

    mb = meshes.bounds
    z_high = float(mb[1][2]) + 5.0
    start_z = drone_height  # 飞行高度 (绝对)

    # 8 个水平方向，用于间隙检查
    horiz_dirs = [
        [math.cos(a), math.sin(a), 0.0]
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)
    ]

    for _ in range(max_attempts):
        x = random.uniform(mb[0][0], mb[1][0])
        y = random.uniform(mb[0][1], mb[1][1])

        # 1. 飞行高度下方必须存在支撑面 (地面或家具)，且不悬空过高
        locations, _, _ = intersector.intersects_location(
            ray_origins=[[x, y, z_high]], ray_directions=[[0.0, 0.0, -1.0]]
        )
        if len(locations) == 0:
            continue
        below = locations[locations[:, 2] < start_z - 0.1]
        if len(below) == 0:
            continue
        floor_z = float(below[:, 2].max())  # 紧贴飞行高度下方最高的支撑面
        if start_z - floor_z > 3.0:  # 离地过高 (悬空)，跳过
            continue

        drone_pos = [float(x), float(y), start_z]
        origin_np = np.array(drone_pos)

        # 2. 间隙检查 (8 条水平射线，最近命中需大于阈值)
        locs2, _, _ = intersector.intersects_location(
            ray_origins=[drone_pos] * len(horiz_dirs),
            ray_directions=horiz_dirs,
            multiple_hits=False,
        )
        too_close = False
        for loc in locs2:
            if float(np.linalg.norm(loc - origin_np)) < start_clearance:
                too_close = True
                break
        if too_close:
            continue

        # 3. 不在任何 item bbox 内
        in_bbox = False
        for items in labels_data.values():
            for item in items:
                if check_bbox_inside(drone_pos, item["bbox"], dimension="3D"):
                    in_bbox = True
                    break
            if in_bbox:
                break
        if in_bbox:
            continue

        # 4. 与已有起点保持间隔 (跨任务组分散)
        if existing_starts:
            min_sep = min(
                float(np.linalg.norm(origin_np - np.array(s))) for s in existing_starts
            )
            if min_sep < start_min_sep:
                continue

        return drone_pos

    return None


def generate_targets_path(
    labels_data, targets_num, meshes, intersector, existing_starts=None
):
    # Note: Cleaning data before generation
    labels_data_buffer = copy.deepcopy(labels_data)

    #
    # 1. 基于 mesh 生成初始位置
    #

    start_pos = sample_start_position(
        meshes, intersector, labels_data_buffer, existing_starts
    )
    if start_pos is None:
        return []

    #
    # 2. 抽样生成目标点路径
    #

    # <标签抽样规则>
    # 1: 同一个 item 不会被重复选中
    # 2: item 数量少于目标点数量，则以选中的 items 数量为准

    # <有效性检查>
    # 1: 位置检查 (检查上一个目标点是否位于当前 item bbox 中)
    # 2: 距离检查 (检查上一个目标点与当前目标点之间的距离)
    # 3: 可视性检查 (基于 mesh 射线检测，首个命中点是否落在目标 bbox 内)

    # <节点数据组成>
    # id: 节点序号 (起点为0)
    # pos: 将当前位置与 bbox 中心连线与 bbox 的相交点，往回偏移预设位移量的点
    # yaw: pos 朝向对应 item bbox 中心的角度
    # item: 节点对应的 item

    start_node = {"id": 0, "pos": start_pos, "item": None}
    targets_path = [start_node]  # 添加起始位置

    labels_list = list(labels_data_buffer.keys())
    count = 0  # 计数已选中的 items
    selected_items_set = set()  # 记录已选中的 items ids
    last_pos = start_pos  # 记录上一个目标点的位置

    while count < targets_num:
        found_new_item = False  # 本轮遍历是否找到新的 item

        random_labels = labels_list.copy()
        random.shuffle(random_labels)  # 增加 labels 随机性

        for label in random_labels:
            if count >= targets_num:
                break

            items = labels_data_buffer[label]
            random.shuffle(items)  # 增加 items 随机性

            for item in items:
                item_id = item["ins_id"]
                if item_id in selected_items_set:
                    continue

                # Check 1: 位置检查 (using bbox)
                if check_bbox_inside(last_pos, item["bbox"]):
                    continue

                # Check 2: 距离检查
                cur_pos = calculate_target_pos(last_pos, item)
                distance = float(
                    np.linalg.norm(np.array(cur_pos) - np.array(last_pos))
                )  # 3D Dist
                if distance < dist_thr[0] or distance > dist_thr[1]:
                    continue

                # Check 3: 可视性检查 (mesh 射线)
                if not check_visibility_meshes(last_pos, item, intersector):
                    continue

                # 构造路径节点 (id + pos + yaw + item)
                cur_center = get_bbox_center(item["bbox"])  # 3D center point
                cur_yaw = calculate_target_yaw(
                    cur_pos, [cur_center[0], cur_center[1]]
                )  # yaw
                selected_item = {
                    "label": label,
                    "ins_id": item["ins_id"],
                    "bbox": item["bbox"],
                }  # item
                node = {
                    "id": count + 1,
                    "pos": cur_pos,
                    "yaw": cur_yaw,
                    "item": selected_item,
                }
                targets_path.append(node)

                # 更新数据
                last_pos = cur_pos
                selected_items_set.add(item_id)
                count += 1
                found_new_item = True
                break

            if count >= targets_num:
                break
        if not found_new_item:
            break

    return targets_path


def targets_path_to_txt(path, group_id):
    # Convert target paths to txt (targets path --> all_tasks)

    # Group 1
    # 0.00 0.00 1.50                              # 初始位置
    # 2.687 1.359 1.500 0.20 0.20 0.20 0.471      # 目标点1
    # 4.526 -2.434 1.500 0.20 0.20 0.20 -1.115    # 目标点2
    # -0.584 -3.389 1.500 0.20 0.20 0.20 -2.957   # 目标点3
    # -2.505 -2.127 1.500 0.20 0.20 0.20 2.588    # 目标点4

    # 任务组序号
    txt_content = [f"Group {group_id}"]

    # 初始位置  # 格式：x y z yaw
    start_node = path[0]
    start_pos = start_node["pos"]
    txt_content.append(f"{start_pos[0]:.2f} {start_pos[1]:.2f} {start_pos[2]:.2f}")

    # 目标点  # 格式：x y z x_range y_range z_range yaw
    for i in range(1, len(path)):
        node = path[i]
        target_pos = node["pos"]
        target_yaw = node["yaw"]
        line = (
            f"{target_pos[0]:.3f} {target_pos[1]:.3f} {target_pos[2]:.3f} "
            f"{disturb_pos[0]:.2f} {disturb_pos[1]:.2f} {disturb_pos[2]:.2f} "
            f"{target_yaw:.3f}"
        )
        txt_content.append(line)

    targets_txt = "\n".join(txt_content)
    return targets_txt


def _slice_section_xy(meshes, z):
    # 单层水平截面 → 世界坐标 2D 折线列表 (失败返回 [])
    try:
        section = meshes.section(plane_origin=[0, 0, float(z)], plane_normal=[0, 0, 1])
        if section is None:
            return []
        return [np.array(poly)[:, :2] for poly in section.discrete]
    except Exception:
        return []


def compute_floor_section(meshes, labels_data):
    # 提取墙体水平轮廓: B 抬高切面带 → C 竖直连续性(占用网格) → A bbox 掩膜
    # 返回世界坐标 2D 折线列表 (仅墙体)，失败返回 None

    mb = meshes.bounds
    z_floor = float(mb[0][2])
    z_ceil = float(mb[1][2])

    z_lo = z_floor + wall_slice_bottom
    z_hi = z_ceil - wall_slice_top

    # B: 在切面带内取多层；带退化时回退到单层
    if z_hi <= z_lo:
        heights = [z_floor + 0.15]
    else:
        heights = list(np.linspace(z_lo, z_hi, wall_slice_num))

    slices = [_slice_section_xy(meshes, h) for h in heights]
    if not any(slices):
        return None

    res = wall_grid_res

    def cell(x, y):
        return (int(math.floor(x / res)), int(math.floor(y / res)))

    # C: 占用网格统计每个格子被多少层切到 (墙体贯通全高 → 各层都切到)
    counts = {}
    for layer in slices:
        touched = set()
        for line in layer:
            for k in range(len(line) - 1):
                p0, p1 = line[k], line[k + 1]
                seg_len = float(np.linalg.norm(p1 - p0))
                steps = max(1, int(seg_len / (res * 0.5)))
                for t in np.linspace(0.0, 1.0, steps + 1):
                    px = p0[0] + t * (p1[0] - p0[0])
                    py = p0[1] + t * (p1[1] - p0[1])
                    touched.add(cell(px, py))
        for c in touched:
            counts[c] = counts.get(c, 0) + 1

    n_layers = len(slices)
    need = max(1, int(math.ceil(wall_continuity * n_layers)))
    wall_cells = {c for c, n in counts.items() if n >= need}
    if not wall_cells:
        return None

    # A: 收集需排除的家具 bbox (XY 范围，排除 banned_labels)
    furniture_boxes = []
    for label, items in labels_data.items():
        if label in banned_labels:
            continue
        for item in items:
            xs, ys, _ = get_bbox_coords(item["bbox"])
            furniture_boxes.append((min(xs), max(xs), min(ys), max(ys)))

    def in_furniture(x, y):
        for x0, x1, y0, y1 in furniture_boxes:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return True
        return False

    # 取切面带中部那一层的原始折线，按"墙格子 + 非家具"逐折线保留 (保持线条清晰)
    base = next((s for s in slices[len(slices) // 2 :] if s), None)
    if base is None:
        base = next((s for s in slices if s), [])

    wall_lines = []
    for line in base:
        if len(line) < 2:
            continue
        total = len(line)
        in_wall = sum(1 for p in line if cell(p[0], p[1]) in wall_cells)
        in_furn = sum(1 for p in line if in_furniture(p[0], p[1]))
        if in_furn / total > (1.0 - wall_keep_ratio):  # 主要落在家具内 → 丢
            continue
        if in_wall / total < wall_keep_ratio:  # 连续性不足 → 丢
            continue
        wall_lines.append(line)

    return wall_lines if wall_lines else None


def plot_floor_plan(
    labels_data,
    floor_section,
    targets_path,
    scene_name,
    image_png_path=None,
    image_pickle_path=None,
):
    fig, ax = plt.subplots(figsize=(16, 10))

    #
    # Mesh 截面底图
    #

    if floor_section:
        for line in floor_section:
            ax.plot(
                line[:, 0],
                line[:, 1],
                color="grey",
                linewidth=0.8,
                alpha=0.6,
                zorder=1,
            )

    #
    # Path
    #

    # Nodes
    for i, node in enumerate(targets_path):
        color = "red" if node["id"] == 0 else "green"
        label = "start" if node["id"] == 0 else "target"
        markersize = 8 if node["id"] == 0 else 6

        # pos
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
        if i > 0:
            cur_pos = np.array([node["pos"][0], node["pos"][1]])
            yaw_rad = node["yaw"]
            dir_vec = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])

            arrow_length = 0.5
            arrow_end = cur_pos + dir_vec * arrow_length
            arrow = FancyArrowPatch(
                cur_pos,
                arrow_end,
                arrowstyle="->",
                color="green",
                linewidth=1.5,
                linestyle="--",
                mutation_scale=12,
                zorder=500,
            )
            ax.add_patch(arrow)

    # Lines
    for i in range(len(targets_path) - 1):
        start_pos = targets_path[i]["pos"]
        end_pos = targets_path[i + 1]["pos"]
        arrow = FancyArrowPatch(
            start_pos,
            end_pos,
            arrowstyle="->",
            color="orange",
            linewidth=1.5,
            mutation_scale=12,
            zorder=500,
        )
        ax.add_patch(arrow)

    # Items
    items_id = []
    for node in targets_path:
        if node["id"] == 0:
            continue

        center_x, center_y, center_z = get_bbox_center(node["item"]["bbox"])
        items_id.append(node["item"]["ins_id"])

        width = 0.8
        height = 0.5
        angle = 0

        t = np.linspace(0, 2 * np.pi, 100)
        ellipse_x = (
            center_x
            + width * np.cos(t) * np.cos(angle)
            - height * np.sin(t) * np.sin(angle)
        )
        ellipse_y = (
            center_y
            + width * np.cos(t) * np.sin(angle)
            + height * np.sin(t) * np.cos(angle)
        )

        ax.plot(
            ellipse_x, ellipse_y, color="red", linestyle="--", alpha=0.7, linewidth=1.5
        )
        ax.text(
            center_x,
            center_y + 0.3,
            f"{node['id']}",
            color="red",
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=500,
        )

    #
    # Labels
    #

    plot_labels = True
    if plot_labels:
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
                    angles = [
                        np.arctan2(bottom_y[i] - center_y, bottom_x[i] - center_x)
                        for i in range(4)
                    ]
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

                    label_text_color = "red" if ins_id in items_id else "black"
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

    # Plot Configuration
    ax.set_xlabel("X axis")
    ax.set_ylabel("Y axis")
    ax.set_title(scene_name)
    ax.grid(True, alpha=1)

    def process_legend(ax):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(
            by_label.values(),
            by_label.keys(),
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0.0,
        )

    process_legend(ax)
    ax.set_aspect("equal", adjustable="box")

    # Save Plot Png & Pickle
    if image_png_path:
        plt.savefig(image_png_path, dpi=300, bbox_inches="tight")

    if image_pickle_path:
        with open(image_pickle_path, "wb") as file:
            pickle.dump(fig, file)  # type: ignore

    plt.close(fig)
    return fig


def generate_prompts(group_id, targets_path):
    start_yaw = 0.0
    prompts = ["Group " + str(group_id)]

    for i in range(len(targets_path) - 1):
        cur_yaw = math.degrees(start_yaw if i == 0 else targets_path[i]["yaw"])
        next_yaw = math.degrees(targets_path[i + 1]["yaw"])
        yaw_diff = (next_yaw - cur_yaw + 180) % 360 - 180  # Norm (-180 ~ 180)

        if 30 < yaw_diff <= 60:
            direction = "front-left"
        elif 60 < yaw_diff <= 90:
            direction = "left"
        elif 90 < yaw_diff <= 150:
            direction = "rear-left"

        elif -60 <= yaw_diff < -30:
            direction = "front-right"
        elif -90 <= yaw_diff < -60:
            direction = "right"
        elif -150 <= yaw_diff < -90:
            direction = "rear-right"

        elif -30 <= abs(yaw_diff) <= 30:
            direction = "front"
        else:  # 150 < yaw_diff <= 180 or -180 <= yaw_diff < 150
            direction = "rear"

        next_id = targets_path[i + 1]["item"]["ins_id"]
        next_label = targets_path[i + 1]["item"]["label"]
        prompts.append(f"Move to the {direction} {next_label} #{next_id}")

    prompts_txt = "\n".join(prompts)
    return prompts_txt


#
# Tool Func
#


def check_visibility_meshes(cur_pos, next_item, intersector):
    # 基于 mesh 射线检测的可视性检查
    # 从 cur_pos 射向目标 bbox 中心，判断首个命中点：
    #   - 无命中            -> 可视 (目标不在 mesh 中，视线通畅)
    #   - 命中在中心之前无遮挡 -> 可视
    #   - 命中落在目标 bbox 内 -> 可视 (命中目标自身)
    #   - 否则              -> 被其他几何遮挡，不可视

    bbox = next_item["bbox"]
    center_x, center_y, center_z = get_bbox_center(bbox)

    ray_origin = np.array(cur_pos, dtype=np.float64)
    ray_vec = np.array([center_x, center_y, center_z]) - ray_origin
    ray_len = float(np.linalg.norm(ray_vec))
    if ray_len < 1e-6:
        return True
    ray_dir = ray_vec / ray_len

    locations, _, _ = intersector.intersects_location(
        ray_origins=[ray_origin], ray_directions=[ray_dir]
    )
    if len(locations) == 0:
        return True

    dists = np.linalg.norm(locations - ray_origin, axis=1)
    first_hit = locations[int(np.argmin(dists))]
    first_dist = float(np.min(dists))

    # 中心之前没有遮挡
    if first_dist >= ray_len - visibility_margin:
        return True

    # 首个命中点落在目标 bbox 内 (扩张余量)
    if check_bbox_inside(first_hit, bbox, dimension="3D", margin=visibility_margin):
        return True

    return False


def check_ray_collision(cur_pos, next_pos, intersector):
    # 检查射线碰撞 (判断第一个碰撞点的信息)

    ray_origin = np.array(cur_pos)
    ray_vec = np.array(next_pos) - ray_origin
    ray_len = float(np.linalg.norm(ray_vec))
    if ray_len < 1e-6:
        return True

    locations, _, _ = intersector.intersects_location(
        ray_origins=[ray_origin], ray_directions=[ray_vec / ray_len]
    )

    if len(locations) > 0:
        min_dist = np.min(np.linalg.norm(locations - ray_origin, axis=1))
        if min_dist < (ray_len - 1e-4):
            return False
    return True


def check_bbox_inside(point, bbox, dimension="3D", margin=0.0):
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


def get_bbox_coords(bbox):
    x_coords = [point["x"] for point in bbox]
    y_coords = [point["y"] for point in bbox]
    z_coords = [point["z"] for point in bbox]
    return [x_coords, y_coords, z_coords]


def get_bbox_center(bbox):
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


def calculate_target_pos(cur_pos, item, offset_pos=0.5, max_obs_dist=2.0):
    # 1. 提取 BBox 边界信息
    bbox = item["bbox"]
    x_range, y_range, z_range = get_bbox_coords(bbox)
    x_min, x_max = min(x_range), max(x_range)
    y_min, y_max = min(y_range), max(y_range)
    z_min, z_max = min(z_range), max(z_range)

    next_center = get_bbox_center(bbox)

    # 2. 计算 2D 方向向量
    cur_pos_2d = np.array([cur_pos[0], cur_pos[1]], dtype=np.float64)
    next_center_2d = np.array([next_center[0], next_center[1]], dtype=np.float64)

    segment_vec = next_center_2d - cur_pos_2d
    segment_len = np.linalg.norm(segment_vec)

    if segment_len < 1e-6:
        return cur_pos

    segment_dir = segment_vec / segment_len

    # 3. 寻找射线与 2D BBox 矩形边界的交点
    intersect_t = float("inf")
    faces = [(0, x_min), (0, x_max), (1, y_min), (1, y_max)]

    for axis_idx, plane_val in faces:
        if abs(segment_dir[axis_idx]) < 1e-10:
            continue

        # 计算射线到达边界的参数 t
        t = (plane_val - cur_pos_2d[axis_idx]) / segment_dir[axis_idx]

        # t 必须在当前位置和中心点之间
        if 0 <= t <= segment_len:
            other_axis = 1 - axis_idx
            point_val = cur_pos_2d[other_axis] + t * segment_dir[other_axis]

            limits = [y_min, y_max] if axis_idx == 0 else [x_min, x_max]
            if limits[0] - 1e-4 <= point_val <= limits[1] + 1e-4:
                if t < intersect_t:
                    intersect_t = t

    # 如果没找到交点，则取边缘位置
    closest_t = intersect_t if intersect_t != float("inf") else segment_len

    # 4. 计算理想的观测距离 (Desired distance)
    width = x_max - x_min
    height = y_max - y_min
    diag_dist_2d = np.sqrt(width**2 + height**2)
    dist_desired = min((diag_dist_2d / 2.0) + offset_pos, 1.5)

    # 5. 计算从中心点向后退的距离
    dist_intersect_to_center = segment_len - closest_t
    back_off_dist = dist_desired - dist_intersect_to_center
    back_off_dist = min(back_off_dist, max_obs_dist)

    target_t = np.clip(closest_t - back_off_dist, 0, closest_t)
    target_pos_2d = cur_pos_2d + target_t * segment_dir

    # 6. 计算高度
    mean_z = (z_min + z_max) / 2.0
    target_z = mean_z if mean_z > 1.0 else (z_max + 0.1)
    target_z = np.clip(target_z, 1.0, 1.5)

    return [float(target_pos_2d[0]), float(target_pos_2d[1]), float(target_z)]


def calculate_target_yaw(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return math.atan2(dy, dx)


def main():
    # Bash
    if len(sys.argv) < 6:
        print("参数错误!")
        print(
            "使用方法: python3 nav_targets_generator.py "
            "<groups_num> <targets_num> <scene_path> <tasks_path> <start_id>"
        )
        sys.exit(1)
    groups_num, targets_num, scene_path, tasks_path, start_id = sys.argv[1:6]

    #
    # 1. Read & Clean Metadata
    #

    groups_num = int(groups_num)
    targets_num = int(targets_num)
    start_id = int(start_id)
    scene_name = os.path.basename(os.path.normpath(scene_path))

    labels_file = os.path.join(scene_path, "labels.json")
    ply_file = os.path.join(scene_path, f"{scene_name}_collision.ply")

    tasks_file = os.path.join(tasks_path, "all_tasks.txt")
    prompts_file = os.path.join(tasks_path, "prompts.txt")

    if os.path.exists(tasks_path):
        shutil.rmtree(tasks_path)
    os.makedirs(tasks_path)

    # 输入校验: labels.json 与碰撞 mesh 必须存在
    if not os.path.exists(labels_file):
        print(f"错误: labels.json 不存在: {labels_file}")
        sys.exit(1)
    if not os.path.exists(ply_file):
        print(f"错误: 碰撞 mesh 不存在: {ply_file}")
        print("请先用 usd_to_ply.py 将 *_collision.usd 转换为 *_collision.ply")
        sys.exit(1)

    # Read Meta
    labels_data = read_labels_data(labels_file)

    # Load Mesh
    print("正在加载碰撞 mesh...")
    meshes, intersector = load_mesh(ply_file)
    if meshes is None:
        print(f"错误: 碰撞 mesh 加载失败或为空: {ply_file}")
        sys.exit(1)
    print(f"加载成功: {len(meshes.faces)} 面")

    # 坐标对齐自检
    if not check_mesh_alignment(meshes, labels_data):
        print("错误: mesh 与 labels.json 坐标系不匹配 (XY 包围盒无重叠)!")
        print("请检查 usd_to_ply.py 的坐标变换是否正确。")
        sys.exit(1)

    # Clean Meta
    cleaned_labels_data = clean_labels_data(labels_data, meshes, intersector)

    # 预计算墙体截面 (一次，绘图复用；用原始 labels 做家具掩膜更完整)
    floor_section = compute_floor_section(meshes, labels_data)
    print("-" * 100 + "\n")

    #
    # 2. Generate Targets Paths & Prompts & Floor Plan
    #

    valid_groups_num = 0  # 有效任务组数
    failed_count = 0  # 失败次数统计
    max_attempts = 100  # 最大失败尝试次数
    task_contents = []
    prompts_content = []
    existing_starts = []  # 跨任务组起点，用于分散

    while valid_groups_num < groups_num and failed_count < max_attempts:
        # Targets Path
        print(f"正在生成第 {valid_groups_num + 1}/{groups_num} 组任务...")
        targets_path = generate_targets_path(
            cleaned_labels_data, targets_num, meshes, intersector, existing_starts
        )

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            print(
                f"× 任务组生成失败, 尝试重新生成！ (失败次数: {failed_count}/{max_attempts})\n"
            )
            continue

        valid_groups_num += 1
        existing_starts.append(targets_path[0]["pos"])
        print(
            f"✓ 成功生成第 {valid_groups_num}/{groups_num} 组有效任务！ (目标点数量: {len(targets_path) - 1})\n"
        )

        task_contents.append(targets_path_to_txt(targets_path, start_id))

        # Floor Plan
        image_png_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        image_pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")
        plot_floor_plan(
            cleaned_labels_data,
            floor_section,
            targets_path,
            scene_name,
            image_png_path,
            image_pickle_path,
        )

        # Prompts
        prompts_content.append(generate_prompts(start_id, targets_path))
        start_id += 1

    if valid_groups_num < groups_num:
        print(
            f"警告: 只生成 {valid_groups_num}/{groups_num} 个有效任务组！ (最大失败尝试次数: {max_attempts})"
        )

    #
    # 3. Write description files for task groups
    #

    # all_tasks.txt
    tasks_contents = "\n".join(task_contents) + "\n"
    with open(tasks_file, "w", encoding="utf-8") as f:
        f.write(tasks_contents)

    # prompts.txt
    prompts_content = "\n".join(prompts_content) + "\n"
    with open(prompts_file, "w", encoding="utf-8") as f:
        f.write(prompts_content)


if __name__ == "__main__":
    main()
