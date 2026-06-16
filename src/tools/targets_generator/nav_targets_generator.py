#!/usr/bin/env python3

import argparse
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
from matplotlib.patches import FancyArrowPatch, Polygon

drone_height = 1.50  # 无人机相对地面高度 (m)
start_min_sep = 3.0  # 跨任务组起点最小间隔 (m)
horizontal_clearance = 0.4  # 水平方向最小间隙 (m)
vertical_clearance = 0.3  # 头顶最小余量 (m)
visibility_margin = 0.1  # 可视性判定的 bbox 扩张余量 (m)
visibility_ratio_thr = 0.5  # 可视性采样点可见占比阈值

volume_thr = [0.1, 20]  # 体积阈值 (m^2)
flat_thr = 0.1  # 扁平度阈值
height_thr = [0.2, 2.0]  # 高度阈值 (m)
cover_thr = 0.75  # 重叠面积比例阈值
banned_labels = ["house"]  # 禁止出现的标签

dist_thr = [2.5, 10.0]  # 相邻目标点之间的距离阈值 (m)
disturb_pos = [0.2, 0.2, 0.0]  # 目标点位置扰动值 (m)

camera_hfov = 69.2  # 相机水平视场角 (deg)
camera_vfov = 54.7  # 相机竖直视场角 (deg)
obs_dist_thr = [0.8, 3.5]  # 观测点离物体中心的距离范围 (m)
obs_z_thr = [0.5, 2.0]  # 观测点高度范围 (m)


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
            label = label.replace("_", " ").replace("  ", " ")  # 替换下划线和多余空格为单个空格

            ins_id = item.get("ins_id", "N/A")
            bbox = item["bounding_box"]

            if label not in label_data:  # Necessary!
                label_data[label] = []

            label_data[label].append({"ins_id": ins_id, "bbox": bbox})

    return label_data


def load_occ_grid(scene_path, scene_name):
    # 加载 3dgs 占用栅格 (.bin + .json)，返回 grid_ctx dict

    bin_path = os.path.join(scene_path, f"{scene_name}_occ.bin")
    json_path = os.path.join(scene_path, f"{scene_name}_occ.json")

    if not os.path.exists(bin_path):
        print(f"错误: 占用栅格 .bin 不存在: {bin_path}")
        sys.exit(1)
    if not os.path.exists(json_path):
        print(f"错误: 占用栅格 .json 不存在: {json_path}")
        sys.exit(1)

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    dims = tuple(meta["dims"])  # (nx, ny, nz)
    occ = np.fromfile(bin_path, dtype=np.uint8).reshape(dims).astype(bool)
    origin = np.array(meta["origin"], dtype=np.float64)
    resolution = float(meta["resolution"])

    print(f"加载占用栅格: dims={dims}, res={resolution}m, " f"占用格 {int(occ.sum())}/{occ.size}")

    return {
        "occ": occ,
        "origin": origin,
        "resolution": resolution,
        "dims": dims,
    }


#
# Grid helpers
#


def world_to_grid(pos, grid_ctx):
    # 世界坐标 → 栅格索引, 越界返回 (None, None, None)

    origin = grid_ctx["origin"]
    res = grid_ctx["resolution"]
    dims = grid_ctx["dims"]

    ix = int(np.floor((pos[0] - origin[0]) / res))
    iy = int(np.floor((pos[1] - origin[1]) / res))
    iz = int(np.floor((pos[2] - origin[2]) / res))

    if 0 <= ix < dims[0] and 0 <= iy < dims[1] and 0 <= iz < dims[2]:
        return ix, iy, iz
    return None, None, None


def world_to_grid_xy(x, y, grid_ctx):
    # 世界 XY → 栅格索引 (仅 XY), 越界返回 (None, None)

    origin = grid_ctx["origin"]
    res = grid_ctx["resolution"]
    dims = grid_ctx["dims"]

    ix = int(np.floor((x - origin[0]) / res))
    iy = int(np.floor((y - origin[1]) / res))

    if 0 <= ix < dims[0] and 0 <= iy < dims[1]:
        return ix, iy
    return None, None


def trace_ray_3d(start, direction, max_dist, grid_ctx):
    # 3D DDA (Amanatides & Woo) 体素遍历
    # 从 start 沿 direction (需已归一化) 追踪, 最多 max_dist
    # 返回 (first_hit_xyz, distance) 或 (None, float("inf"))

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


def clean_labels_data(labels_data):
    # 基于标签规则过滤无效 item，并消除重叠过大的 item

    cleaned_labels_data = copy.deepcopy(labels_data)

    #
    # 1、剔除无效 items
    #

    for label, items in list(cleaned_labels_data.items()):
        valid_items = []
        for item in items:
            bbox = item["bbox"]

            x_coords, y_coords, z_coords = get_bbox_coords(bbox)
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


def sample_start_position(grid_ctx, labels_data, existing_starts=None, max_attempts=500):
    # 基于栅格采样安全的初始位置
    # 起点固定在飞行高度，要求下方有支撑、点位安全，且与已有起点保持间隔

    if existing_starts is None:
        existing_starts = []

    origin = grid_ctx["origin"]
    dims = grid_ctx["dims"]
    res = grid_ctx["resolution"]

    grid_x_max = origin[0] + dims[0] * res
    grid_y_max = origin[1] + dims[1] * res
    start_z = drone_height

    for _ in range(max_attempts):
        x = random.uniform(origin[0], grid_x_max)
        y = random.uniform(origin[1], grid_y_max)

        # 1. 飞行高度下方必须存在支撑面 (地面或家具)，且不悬空过高 (起点专属)
        ix, iy = world_to_grid_xy(x, y, grid_ctx)
        if ix is None:
            continue

        iz_stop = int((start_z - 0.1 - origin[2]) / res)
        floor_iz = None
        for iz in range(min(iz_stop, dims[2] - 1), -1, -1):
            if grid_ctx["occ"][ix, iy, iz]:
                floor_iz = iz
                break
        if floor_iz is None:
            continue

        floor_z = origin[2] + (floor_iz + 0.5) * res  # 紧贴飞行高度下方最高的支撑面
        if start_z - floor_z > 3.0:  # 离地过高 (悬空)，跳过
            continue

        drone_pos = [float(x), float(y), start_z]

        # 2. 点位安全检查
        if not is_point_safe(drone_pos, grid_ctx, labels_data):
            continue

        # 3. 与已有起点保持间隔 (跨任务组分散)
        if existing_starts:
            origin_np = np.array(drone_pos)
            min_sep = min(float(np.linalg.norm(origin_np - np.array(s))) for s in existing_starts)
            if min_sep < start_min_sep:
                continue

        return drone_pos

    return None


def generate_targets_path(labels_data, targets_num, grid_ctx, existing_starts=None):
    # Note: Cleaning data before generation
    labels_data_buffer = copy.deepcopy(labels_data)

    #
    # 1. 生成初始位置
    #

    start_pos = sample_start_position(grid_ctx, labels_data_buffer, existing_starts)
    if start_pos is None:
        return []

    #
    # 2. 生成目标点路径
    #

    # [标签抽样规则]
    # - 1: 同一个 item 不会被重复选中
    # - 2: item 数量少于目标点数量，则以选中的 items 数量为准

    # [有效性检查]
    # - 1: 位置检查 (检查上一个目标点是否位于当前 item bbox 中)
    # - 2: 距离检查 (检查上一个目标点与当前目标点之间的距离)
    # - 3: 可视性检查 (基于栅格射线检测，首个命中点是否落在目标 bbox 内)

    # [节点数据组成]
    # - id: 节点序号 (起点为0)
    # - pos: 将当前位置与 bbox 中心连线与 bbox 的相交点，往回偏移预设位移量的点
    # - yaw: pos 朝向对应 item bbox 中心的角度
    # - item: 节点对应的 item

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

                # 计算目标点位置
                cur_pos = calculate_target_pos(last_pos, item)

                # Check 1: 位置简单检查 (3d bbox)
                if check_bbox_inside(last_pos, item["bbox"]):
                    continue

                # Check 2: 距离检查
                distance = float(np.linalg.norm(np.array(cur_pos) - np.array(last_pos)))  # 3D Dist
                if distance < dist_thr[0] or distance > dist_thr[1]:
                    continue

                # Check 3: 可视性检查 (从真实观测点 cur_pos 出发)
                if not check_visibility(cur_pos, item, grid_ctx):
                    continue

                # Check 4: 观测点安全检查
                if not is_point_safe(cur_pos, grid_ctx, labels_data_buffer, ignore_ins_id=item_id):
                    continue

                # 构造路径节点 (id + pos + yaw + item)
                cur_center = get_bbox_center(item["bbox"])  # pos (3d point)

                cur_yaw = calculate_target_yaw(cur_pos, [cur_center[0], cur_center[1]])  # yaw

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


def plot_floor_plan(
    labels_data,
    targets_path,
    scene_name,
    image_png_path=None,
    image_pickle_path=None,
):
    fig, ax = plt.subplots(figsize=(16, 10))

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
        ellipse_x = center_x + width * np.cos(t) * np.cos(angle) - height * np.sin(t) * np.sin(angle)
        ellipse_y = center_y + width * np.cos(t) * np.sin(angle) + height * np.sin(t) * np.cos(angle)

        ax.plot(ellipse_x, ellipse_y, color="red", linestyle="--", alpha=0.7, linewidth=1.5)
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


def check_visibility(cur_pos, next_item, grid_ctx):
    # 多点采样可视性: 从 cur_pos 射向目标 bbox 的 5 个采样点 (中心 + 4 个侧面中心)
    # 使用 3D DDA 追踪占用栅格，可见占比 ≥ visibility_ratio_thr 即判可视

    # 单条射线可见判据:
    # - 无命中 -> 可见 (目标不在栅格中，视线通畅)
    # - 采样点之前无遮挡 -> 可见 (首个命中 ≥ 到采样点距离 - margin)
    # - 首个命中落在 bbox 内 -> 可见 (命中目标自身)
    # - 否则 -> 被其他几何遮挡，不可见

    bbox = next_item["bbox"]
    x_coords, y_coords, _ = get_bbox_coords(bbox)
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    cx, cy, cz = get_bbox_center(bbox)

    samples = [
        [cx, cy, cz],  # 中心
        [x_min, cy, cz],  # -X 侧面中心
        [x_max, cy, cz],  # +X 侧面中心
        [cx, y_min, cz],  # -Y 侧面中心
        [cx, y_max, cz],  # +Y 侧面中心
    ]

    origin = np.array(cur_pos, dtype=np.float64)
    visible = 0
    for sample in samples:
        ray_vec = np.array(sample) - origin
        ray_len = float(np.linalg.norm(ray_vec))
        if ray_len < 1e-6:
            visible += 1
            continue
        ray_dir = ray_vec / ray_len

        hit_xyz, hit_dist = trace_ray_3d(origin, ray_dir, ray_len, grid_ctx)

        if hit_xyz is None:
            visible += 1
            continue

        if hit_dist >= ray_len - visibility_margin:  # 采样点之前无遮挡
            visible += 1
        elif check_bbox_inside(  # 首个命中落在 bbox 内 (命中目标自身)
            hit_xyz, bbox, dimension="3D", margin=visibility_margin
        ):
            visible += 1

    return (visible / len(samples)) >= visibility_ratio_thr


def is_point_safe(pos, grid_ctx, labels_data, ignore_ins_id=None):
    # 判断点是否位于可飞自由空间, 起点与目标点共用
    # ignore_ins_id: 跳过指定 item 的 bbox 检查 (目标观测点排除目标自身)

    origin_np = np.array(pos, dtype=np.float64)

    # 0. 点必须在栅格范围内 (无法判定则拒绝)
    ix, iy, iz_start = world_to_grid(pos, grid_ctx)
    if ix is None:
        return False

    # 1. 不在任何 labels bbox 内
    for items in labels_data.values():
        for item in items:
            if ignore_ins_id is not None and item["ins_id"] == ignore_ins_id:
                continue
            if check_bbox_inside(pos, item["bbox"], dimension="3D"):
                return False

    # 2. 不在实体内 (栅格直接查表)
    if grid_ctx["occ"][ix, iy, iz_start]:
        return False

    # 3. 水平间隙 (8 条水平射线，最近命中需 > horizontal_clearance)
    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        direction = np.array([math.cos(a), math.sin(a), 0.0], dtype=np.float64)
        hit_xyz, hit_dist = trace_ray_3d(origin_np, direction, horizontal_clearance, grid_ctx)
        if hit_xyz is not None and hit_dist < horizontal_clearance:
            return False

    # 4. 头顶余量 (向上 1 条射线，最近命中需 > vertical_clearance)
    hit_xyz, hit_dist = trace_ray_3d(
        origin_np,
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        vertical_clearance,
        grid_ctx,
    )
    if hit_xyz is not None and hit_dist < vertical_clearance:
        return False

    return True


def calculate_target_pos(cur_pos, item):
    # 观测点 = 沿「中心→来向」方向, 离物体中心 dist_desired 处
    # dist_desired 由相机 FOV + 物体大小决定，以保证物体能框进画面

    # 1. 提取 BBox 边界信息
    bbox = item["bbox"]
    x_range, y_range, z_range = get_bbox_coords(bbox)
    x_min, x_max = min(x_range), max(x_range)
    y_min, y_max = min(y_range), max(y_range)
    z_min, z_max = min(z_range), max(z_range)

    next_center = get_bbox_center(bbox)

    # 2. 计算 2D 方向向量 (cur → center)
    cur_pos_2d = np.array([cur_pos[0], cur_pos[1]], dtype=np.float64)
    next_center_2d = np.array([next_center[0], next_center[1]], dtype=np.float64)

    segment_vec = next_center_2d - cur_pos_2d
    segment_len = float(np.linalg.norm(segment_vec))

    if segment_len < 1e-6:
        return cur_pos

    segment_dir = segment_vec / segment_len

    # 3. 按相机 FOV + 物体大小算理想观测距离 (离中心)
    #    水平用 footprint 对角线 (保守), 竖直用物体高度; 取两方向较远者保证框得进画面
    footprint_w = x_max - x_min
    footprint_d = y_max - y_min
    half_diag = math.sqrt(footprint_w**2 + footprint_d**2) / 2.0  # 水平半尺寸
    half_height = (z_max - z_min) / 2.0  # 竖直半尺寸

    d_h = half_diag / math.tan(math.radians(camera_hfov / 2.0))
    d_v = half_height / math.tan(math.radians(camera_vfov / 2.0))
    dist_desired = float(np.clip(max(d_h, d_v), obs_dist_thr[0], obs_dist_thr[1]))

    # 4. 求连线进入 bbox 矩形的边界距离 (用于保证观测点在物体外)
    closest_t = segment_len
    for axis_idx, plane_val in [(0, x_min), (0, x_max), (1, y_min), (1, y_max)]:
        if abs(segment_dir[axis_idx]) < 1e-10:
            continue
        t = (plane_val - cur_pos_2d[axis_idx]) / segment_dir[axis_idx]
        if 0 <= t <= segment_len:
            other_axis = 1 - axis_idx
            point_val = cur_pos_2d[other_axis] + t * segment_dir[other_axis]
            limits = [y_min, y_max] if axis_idx == 0 else [x_min, x_max]
            if limits[0] - 1e-4 <= point_val <= limits[1] + 1e-4:
                closest_t = min(closest_t, t)
    boundary_dist_to_center = segment_len - closest_t  # 边界到中心的距离

    # 5. 离中心距离夹紧: ≥ 边界距离 (不进 bbox), ≤ segment_len (不越过 cur)
    d_center = float(np.clip(dist_desired, boundary_dist_to_center, segment_len))
    target_pos_2d = next_center_2d - d_center * segment_dir

    # 6. 计算高度: 取物体中心高度, 截断到 obs_z_thr
    target_z = float(np.clip((z_min + z_max) / 2.0, obs_z_thr[0], obs_z_thr[1]))

    return [float(target_pos_2d[0]), float(target_pos_2d[1]), target_z]


def calculate_target_yaw(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return math.atan2(dy, dx)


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


def main():
    # Args
    parser = argparse.ArgumentParser(description="导航目标点生成器")
    parser.add_argument("--groups-num", type=int, required=True, help="任务组数量")
    parser.add_argument("--targets-num", type=int, required=True, help="每组目标点数量")
    parser.add_argument("--scene-path", required=True, help="场景目录")
    parser.add_argument("--tasks-path", required=True, help="任务输出目录")
    parser.add_argument("--start-id", type=int, required=True, help="起始任务组编号")
    args = parser.parse_args()

    groups_num = args.groups_num
    targets_num = args.targets_num
    scene_path = args.scene_path
    tasks_path = args.tasks_path
    start_id = args.start_id

    #
    # 1. Read & Clean Metadata
    #

    # 定义数据路径
    scene_name = os.path.basename(os.path.normpath(scene_path))
    labels_file = os.path.join(scene_path, "labels.json")
    tasks_file = os.path.join(tasks_path, "all_tasks.txt")
    prompts_file = os.path.join(tasks_path, "prompts.txt")

    if os.path.exists(tasks_path):
        shutil.rmtree(tasks_path)
    os.makedirs(tasks_path)

    # 检查数据是否存在
    if not os.path.exists(labels_file):
        print(f"错误: labels.json 不存在: {labels_file}")
        sys.exit(1)

    # 加载数据 (Labels + 占用栅格)
    labels_data = read_labels_data(labels_file)

    print("正在加载 3dgs 占用栅格...")
    grid_ctx = load_occ_grid(scene_path, scene_name)

    # 清洗标签数据
    cleaned_labels_data = clean_labels_data(labels_data)

    #
    # 2. Generate Targets Path & Floor Plan & Prompts
    #

    valid_groups_num = 0  # 有效任务组数
    failed_count = 0  # 失败次数统计
    max_attempts = 100  # 最大失败尝试次数
    task_contents = []
    prompts_content = []
    existing_starts = []  # 跨任务组起点

    while valid_groups_num < groups_num and failed_count < max_attempts:
        # Targets Path
        print(f"正在生成第 {valid_groups_num + 1}/{groups_num} 组任务...")
        targets_path = generate_targets_path(cleaned_labels_data, targets_num, grid_ctx, existing_starts)

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            print(f"× 任务组生成失败, 尝试重新生成！ (失败次数: {failed_count}/{max_attempts})\n")
            continue

        valid_groups_num += 1
        existing_starts.append(targets_path[0]["pos"])
        print(f"✓ 成功生成第 {valid_groups_num}/{groups_num} 组有效任务！ (目标点数量: {len(targets_path) - 1})\n")

        task_contents.append(targets_path_to_txt(targets_path, start_id))

        # Floor Plan
        image_png_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        image_pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")
        plot_floor_plan(
            cleaned_labels_data,
            targets_path,
            scene_name,
            image_png_path,
            image_pickle_path,
        )

        # Prompts
        prompts_content.append(generate_prompts(start_id, targets_path))
        start_id += 1

    if valid_groups_num < groups_num:
        print(f"警告: 只生成 {valid_groups_num}/{groups_num} 个有效任务组！ (最大失败尝试次数: {max_attempts})")

    #
    # 3. Write files for task groups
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
