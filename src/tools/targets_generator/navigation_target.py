#!/usr/bin/env python3

import argparse
import copy
import math
import os
import pickle
import random
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from utils.bbox_utils import calc_disturb, check_bbox_inside, get_bbox_center, get_bbox_coords
from utils.label_utils import clean_labels_data, read_labels_data
from utils.map_utils import is_point_safe, load_occ_grid, plot_floor_plan, trace_ray_3d

start_height = 1.50  # 无人机相对地面高度 (m)
start_pool_stride = 3  # 起点候选池采样步长 (1=全采样)
visibility_margin = 0.1  # 可视性判定的 bbox 扩张余量 (m)

dist_thr = [2.5, 7.5]  # 相邻目标点之间的距离阈值 (m)
disturb_pos = [0.2, 0.2, 0.0]  # 目标点位置扰动值 (m)

max_attempts = 1000  # 最大失败尝试次数

#
# Main Func
#


def generate_targets_path(labels_data, targets_num, grid_ctx):
    # 生成目标点路径 (起点 + 目标点), 返回 targets_path list

    labels_data_buffer = copy.deepcopy(labels_data)  # Note: Cleaning data before generation

    #
    # 1. 生成初始位置
    #

    start_pos = sample_start_position(grid_ctx, labels_data_buffer)
    if start_pos is None:
        return []

    #
    # 2. 生成目标点路径
    #

    # [标签抽样规则]
    # - 同一个 item 不会被重复选中
    # - item 数量少于目标点数量，则以选中的 items 数量为准

    # [有效性检查]
    # - 位置简单检查: 检查上一个目标点是否位于当前 item bbox 中
    # - 距离检查: 检查上一个目标点与当前目标点之间的距离
    # - 可视性检查: 基于栅格射线检测，首个命中点是否落在目标 bbox 内
    # - 观测点安全检查: 基于栅格检查，观测点周围是否存在障碍物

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

                # Check 3: 可视性检查
                if not check_visibility(cur_pos, item, grid_ctx):
                    continue

                # Check 4: 观测点安全检查
                if not is_point_safe(cur_pos, grid_ctx, labels_data_buffer, ignore_ins_id=item_id):
                    continue

                # 构造路径节点 (id + pos + yaw + item + disturb)
                cur_center = get_bbox_center(item["bbox"])

                cur_yaw = calculate_target_yaw(cur_pos, [cur_center[0], cur_center[1]])
                cur_disturb = calc_disturb(item)

                selected_item = {
                    "label": label,
                    "ins_id": item["ins_id"],
                    "bbox": item["bbox"],
                }

                node = {
                    "id": count + 1,
                    "pos": cur_pos,
                    "yaw": cur_yaw,
                    "item": selected_item,
                    "disturb": cur_disturb,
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

    # 路径去重：检查 item 访问顺序是否与之前任一组完全相同
    item_order = tuple(node["item"]["ins_id"] for node in targets_path if node["item"] is not None)
    seen_orders = grid_ctx.setdefault("seen_orders", set())
    if item_order in seen_orders:
        return []
    seen_orders.add(item_order)

    return targets_path


def targets_path_to_txt(path, group_id):
    # 将 targets path 转换为 txt 格式

    # 示例:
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
        disturb = node.get("disturb", disturb_pos)
        line = (
            f"{target_pos[0]:.3f} {target_pos[1]:.3f} {target_pos[2]:.3f} "
            f"{disturb[0]:.2f} {disturb[1]:.2f} {disturb[2]:.2f} "
            f"{target_yaw:.3f}"
        )
        txt_content.append(line)

    targets_txt = "\n".join(txt_content)
    return targets_txt


def render_nav_plan(targets_path, base_pickle_path, final_pickle_path, image_path, scene_name):
    with open(base_pickle_path, "rb") as file:
        fig = pickle.load(file)

    ax = fig.axes[0]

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

    # Items (ellipse markers + id labels)
    for node in targets_path:
        if node["id"] == 0:
            continue

        center_x, center_y, _ = get_bbox_center(node["item"]["bbox"])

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

    # Plot Configuration
    ax.set_title(scene_name)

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

    # Save png
    plt.savefig(image_path, dpi=300, bbox_inches="tight")

    # Save pickle (含 path 叠层的完整图)
    with open(final_pickle_path, "wb") as file:
        pickle.dump(fig, file)

    plt.close(fig)


def generate_prompts(group_id, targets_path):
    # 生成简单的 prompts 对应于目标点路径，返回 prompts_txt 字符串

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
# Utils Func
#


def sample_start_position(grid_ctx, labels_data):
    # 两阶段起始点采样
    # - 阶段 A：枚举 start_height 的所有自由体素构建候选池 (仅首次)
    # - 阶段 B：从中随机选候选池中选择新的起始点

    start_z = start_height
    pool_key = "start_pool"

    # ---- 阶段 A：构建候选池 (仅首次) ----
    if pool_key not in grid_ctx:
        occ_inf = grid_ctx["occ_inflated"]
        occ_raw = grid_ctx["occ"]
        origin = grid_ctx["origin"]
        dims = grid_ctx["dims"]
        res = grid_ctx["resolution"]
        nx, ny, nz = dims

        # drone_height 对应的 Z 索引
        iz_drone = int((start_z - origin[2]) / res)
        if iz_drone < 0 or iz_drone >= nz:
            print(f"错误: 飞行高度 {start_z}m 超出栅格 Z 范围！")
            grid_ctx[pool_key] = []
            return None

        pool = []
        s = start_pool_stride
        for ix in range(0, nx, s):
            for iy in range(0, ny, s):
                # 条件 1: 膨胀栅格中该体素自由
                if occ_inf[ix, iy, iz_drone]:
                    continue

                # 条件 2: 下方存在支撑面 (原始栅格，不悬空 > 3m)
                floor_iz = None
                for iz in range(iz_drone - 1, -1, -1):
                    if occ_raw[ix, iy, iz]:
                        floor_iz = iz
                        break
                if floor_iz is None:
                    continue
                floor_z = origin[2] + (floor_iz + 0.5) * res
                if start_z - floor_z > 3.0:
                    continue

                # 条件 3: 不在 label bbox 内
                wx = origin[0] + (ix + 0.5) * res
                wy = origin[1] + (iy + 0.5) * res
                wz = start_z
                pos = [wx, wy, wz]

                in_bbox = False
                for items in labels_data.values():
                    for item in items:
                        if check_bbox_inside(pos, item["bbox"], dimension="2D"):
                            in_bbox = True
                            break
                    if in_bbox:
                        break
                if in_bbox:
                    continue

                pool.append(pos)

        random.shuffle(pool)
        grid_ctx[pool_key] = pool
        grid_ctx["start_pool_idx"] = 0
        # print(f"  起点候选池: {len(pool)} 个自由位置 (z={start_z}m)")

    # ---- 阶段 B：从候选池中顺序取用 (保证每组起点不同) ----
    pool = grid_ctx[pool_key]
    idx = grid_ctx["start_pool_idx"]
    if idx >= len(pool):
        print("  警告: 起点候选池已耗尽，无法生成起始位置！")
        return None

    pos = list(pool[idx])
    grid_ctx["start_pool_idx"] = idx + 1
    return pos


def check_visibility(cur_pos, next_item, grid_ctx):
    # 7 点采样可视性: 从 cur_pos 射向目标 bbox 的 7 个采样点 (中心 + 6 个面中心)
    # 使用 3D DDA 追踪占用栅格，全部采样点可见才判可视

    # 单条射线可见判据:
    # - 无命中 -> 可见 (目标不在栅格中，视线通畅)
    # - 采样点之前无遮挡 -> 可见 (首个命中 ≥ 到采样点距离 - margin)
    # - 首个命中落在 bbox 内 -> 可见 (命中目标自身)
    # - 否则 -> 被其他几何遮挡，不可见

    bbox = next_item["bbox"]
    x_coords, y_coords, z_coords = get_bbox_coords(bbox)
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    z_min, z_max = min(z_coords), max(z_coords)
    cx, cy, cz = get_bbox_center(bbox)

    samples = [
        [cx, cy, cz],  # 中心
        [x_min, cy, cz],  # -X 面中心
        [x_max, cy, cz],  # +X 面中心
        [cx, y_min, cz],  # -Y 面中心
        [cx, y_max, cz],  # +Y 面中心
        [cx, cy, z_min],  # -Z 面中心
        [cx, cy, z_max],  # +Z 面中心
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

    return visible == len(samples)


def calculate_target_pos(cur_pos, item, offset_pos=0.5, max_obs_dist=2.0):
    # 观测点 = 沿 cur→bbox 方向, 停在 bbox 边界前 (diag/2 + offset) 处, 回退上限 max_obs_dist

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

    # 3. 寻找射线与 2D bbox 矩形边界的交点 (最近进入点)
    intersect_t = float("inf")
    for axis_idx, plane_val in [(0, x_min), (0, x_max), (1, y_min), (1, y_max)]:
        if abs(segment_dir[axis_idx]) < 1e-10:
            continue
        t = (plane_val - cur_pos_2d[axis_idx]) / segment_dir[axis_idx]
        if 0 <= t <= segment_len:
            other_axis = 1 - axis_idx
            point_val = cur_pos_2d[other_axis] + t * segment_dir[other_axis]
            limits = [y_min, y_max] if axis_idx == 0 else [x_min, x_max]
            if limits[0] - 1e-4 <= point_val <= limits[1] + 1e-4:
                if t < intersect_t:
                    intersect_t = t

    closest_t = intersect_t if intersect_t != float("inf") else segment_len

    # 4. 计算理想的观测距离: diag/2 + offset, 不受额外上限约束
    width = x_max - x_min
    depth = y_max - y_min
    diag_dist_2d = math.sqrt(width**2 + depth**2)
    dist_desired = (diag_dist_2d / 2.0) + offset_pos

    # 5. 从 bbox 边界交点往回退, 截断到 max_obs_dist
    dist_intersect_to_center = segment_len - closest_t
    back_off_dist = min(dist_desired - dist_intersect_to_center, max_obs_dist)

    target_t = float(np.clip(closest_t - back_off_dist, 0.0, closest_t))
    target_pos_2d = cur_pos_2d + target_t * segment_dir

    # 6. 计算高度: 取物体中心高度, 截断到 [1.0, 1.5]
    mean_z = (z_min + z_max) / 2.0
    target_z = float(np.clip(mean_z, 1.0, 1.5))

    return [float(target_pos_2d[0]), float(target_pos_2d[1]), target_z]


def calculate_target_yaw(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return math.atan2(dy, dx)


def main():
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

    # 加载 GridMap
    grid_ctx = load_occ_grid(scene_path, scene_name)

    # 加载 Labels
    labels_data = read_labels_data(labels_file)
    cleaned_labels_data = clean_labels_data(labels_data)

    #
    # 2. Generate Targets Path & Floor Plan & Prompts
    #

    valid_groups_num = 0  # 有效任务组数
    failed_count = 0  # 失败次数统计
    task_contents = []
    prompts_content = []

    while valid_groups_num < groups_num and failed_count < max_attempts:
        # Targets Path
        print(f"正在生成第 {valid_groups_num + 1}/{groups_num} 组任务...")
        targets_path = generate_targets_path(cleaned_labels_data, targets_num, grid_ctx)

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            print(f"× 任务组生成失败, 尝试重新生成！ (失败次数: {failed_count}/{max_attempts})\n")
            continue

        valid_groups_num += 1
        print(f"✓ 成功生成第 {valid_groups_num}/{groups_num} 组有效任务！ (目标点数量: {len(targets_path) - 1})\n")

        task_contents.append(targets_path_to_txt(targets_path, start_id))

        # Floor Plan
        image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")
        items_id = {node["item"]["ins_id"] for node in targets_path if node["id"] != 0}

        temp_pickle_path = plot_floor_plan(cleaned_labels_data, highlighted_ids=items_id)
        render_nav_plan(targets_path, temp_pickle_path, pickle_path, image_path, scene_name)
        os.unlink(temp_pickle_path)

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
