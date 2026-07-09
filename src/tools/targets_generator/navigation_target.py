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

import utils

height_range = [1.0, 2.0]  # 飞行高度区间 (m)
start_pool_stride = 3  # 起点候选池采样步长 (1=全采样)

dist_thr = [2.0, 10.0]  # 相邻目标点之间的距离阈值 (m)
disturb_pos = [0.2, 0.2, 0.0]  # 目标点位置扰动值 (m)


#
# Main Func
#


def generate_targets_path(labels_data, targets_num, grid_ctx):

    labels_data_buffer = copy.deepcopy(labels_data)

    #
    # 1. 生成初始位置
    #

    start_pos = sample_start_position(grid_ctx, labels_data_buffer)
    if start_pos is None:
        return []

    #
    # 2. 回溯搜索目标点序列
    #

    # 展平所有 item → 候选列表 (回溯时 shuffle 保证随机性)
    all_items = []
    for label, items in labels_data_buffer.items():
        for item in items:
            all_items.append((label, item))

    dbg = {"none": 0, "bbox": 0, "dist": 0, "vis": 0, "safe": 0}
    backtrack_calls = 0

    def backtrack(last_pos, selected_set, depth):
        nonlocal backtrack_calls
        if depth == targets_num:
            return []

        candidates = all_items.copy()
        random.shuffle(candidates)

        for label, item in candidates:
            item_id = item["ins_id"]
            if item_id in selected_set:
                continue

            backtrack_calls += 1

            # 计算目标点位置
            cur_pos = calculate_target_pos(last_pos, item)
            if cur_pos is None:
                dbg["none"] += 1
                continue

            # Check 1: 位置简单检查 (3d bbox)
            if utils.check_bbox_inside(last_pos, item["bbox"]):
                dbg["bbox"] += 1
                continue

            # Check 2: 距离检查
            distance = float(np.linalg.norm(np.array(cur_pos) - np.array(last_pos)))
            if distance < dist_thr[0] or distance > dist_thr[1]:
                dbg["dist"] += 1
                continue

            # Check 3: 可视性检查
            if not check_visibility(cur_pos, item, grid_ctx):
                dbg["vis"] += 1
                continue

            # Check 4: 观测点安全检查
            if not utils.is_point_safe(cur_pos, grid_ctx, labels_data_buffer, ignore_ins_id=item_id):
                dbg["safe"] += 1
                continue

            result = backtrack(cur_pos, selected_set | {item_id}, depth + 1)
            if result is not None:
                return [(label, item, cur_pos)] + result

        return None

    path = backtrack(start_pos, set(), 0)

    if path is None:
        return []

    #
    # 3. 构造路径节点
    #

    start_node = {"id": 0, "pos": start_pos, "item": None}
    targets_path = [start_node]

    for i, (label, item, cur_pos) in enumerate(path):
        cur_center = utils.get_bbox_center(item["bbox"])
        cur_yaw = calculate_target_yaw(cur_pos, [cur_center[0], cur_center[1]])
        cur_disturb = utils.calc_disturb(item)

        node = {
            "id": i + 1,
            "pos": cur_pos,
            "yaw": cur_yaw,
            "item": {"label": label, "ins_id": item["ins_id"], "bbox": item["bbox"]},
            "disturb": cur_disturb,
        }
        targets_path.append(node)

    #
    # 4. 路径去重
    #

    item_order = tuple(node["item"]["ins_id"] for node in targets_path if node["item"] is not None)
    seen_orders = grid_ctx.setdefault("seen_orders", set())
    if item_order in seen_orders:
        return []
    seen_orders.add(item_order)

    return targets_path


def targets_path_to_txt(path, group_id):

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

        center_x, center_y, _ = utils.get_bbox_center(node["item"]["bbox"])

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
    # - 阶段 A：枚举 height_range 内所有 Z 层、所有 XY (stride) 的自由体素构建候选池 (仅首次)
    # - 阶段 B：从中顺序取用 (循环复用, 保证每组起点不同)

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
                xc, yc, _ = utils.get_bbox_coords(item["bbox"])
                bxmin, bxmax = min(xc), max(xc)
                bymin, bymax = min(yc), max(yc)
                label_bboxes_2d.append((bxmin, bxmax, bymin, bymax))
                xmin_all = min(xmin_all, bxmin)
                xmax_all = max(xmax_all, bxmax)
                ymin_all = min(ymin_all, bymin)
                ymax_all = max(ymax_all, bymax)

        pool = []
        s = start_pool_stride
        for iz in range(iz_min, iz_max + 1):
            zw = origin[2] + (iz + 0.5) * res

            for ix in range(0, nx, s):
                wx = origin[0] + (ix + 0.5) * res

                # 条件 4 X 分量: 在 label bbox 2D 并集内 (否则起点离所有物体太远)
                if not (xmin_all <= wx <= xmax_all):
                    continue

                for iy in range(0, ny, s):
                    # 条件 1: 膨胀栅格中该体素自由
                    if occ_inf[ix, iy, iz]:
                        continue

                    # 条件 2: 下方存在支撑面 (不悬空 > 3m)
                    floor_iz = None
                    for iz2 in range(iz - 1, -1, -1):
                        if occ_inf[ix, iy, iz2]:
                            floor_iz = iz2
                            break
                    if floor_iz is None:
                        continue
                    floor_z = origin[2] + (floor_iz + 0.5) * res
                    if zw - floor_z > 3.0:
                        continue

                    wy = origin[1] + (iy + 0.5) * res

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

    # 阶段 B：从候选池中顺序取用 (循环复用, 保证每组起点不同)
    pool = grid_ctx[pool_key]
    idx = grid_ctx["start_pool_idx"]
    if idx >= len(pool):
        return None

    pos = list(pool[idx])
    grid_ctx["start_pool_idx"] = idx + 1
    return pos


def check_visibility(cur_pos, next_item, grid_ctx):
    # 多射线可视性判断:
    # - 从 cur_pos 射向目标 bbox 的 5 个采样点 (中心 + 4 个侧面中心)
    # - 只要有一条射线无遮挡 (含命中目标自身), 即判可见

    # 单条射线判断依据:
    # - 无命中 -> 视线通畅
    # - 命中点距采样点 < margin -> 采样点前无遮挡
    # - 命中点落在 bbox 内 -> 命中目标自身 (非遮挡)

    bbox = next_item["bbox"]
    x_coords, y_coords, z_coords = utils.get_bbox_coords(bbox)
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    z_min, z_max = min(z_coords), max(z_coords)
    cx, cy, cz = utils.get_bbox_center(bbox)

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

        hit_xyz, hit_dist = utils.trace_ray_3d(origin, ray_dir, ray_len, grid_ctx)

        if hit_xyz is None:
            return True
        if hit_dist >= ray_len:
            return True
        if utils.check_bbox_inside(hit_xyz, bbox, dimension="3D"):
            return True

    return False


def calculate_target_pos(cur_pos, item, offset_pos=0.5, max_obs_dist=2.0):
    # 观测点 = 沿 cur→bbox 方向, 停在 bbox 边界前 (diag/2 + offset) 处, 回退上限 max_obs_dist

    # 1. 提取 BBox 边界信息
    bbox = item["bbox"]
    x_range, y_range, z_range = utils.get_bbox_coords(bbox)
    x_min, x_max = min(x_range), max(x_range)
    y_min, y_max = min(y_range), max(y_range)
    z_min, z_max = min(z_range), max(z_range)

    next_center = utils.get_bbox_center(bbox)

    # 2. 计算 2D 方向向量 (cur → center)
    cur_pos_2d = np.array([cur_pos[0], cur_pos[1]], dtype=np.float64)
    next_center_2d = np.array([next_center[0], next_center[1]], dtype=np.float64)

    segment_vec = next_center_2d - cur_pos_2d
    segment_len = float(np.linalg.norm(segment_vec))

    if segment_len < 1e-6:
        return None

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

    # 退化检查: 回退量过大导致目标点无法离开当前位置
    if float(np.linalg.norm(target_pos_2d - cur_pos_2d)) < 1e-6:
        return None

    # 6. 计算高度: 取物体中心高度, 截断到 height_range
    mean_z = (z_min + z_max) / 2.0
    target_z = float(np.clip(mean_z, *height_range))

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
    # 1. 读取数据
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
    grid_ctx = utils.load_occ_grid(scene_path)

    # 加载 Labels
    labels_data = utils.read_labels_data(labels_file)
    cleaned_labels_data = utils.clean_labels_data(labels_data)

    #
    # 2. 生成任务组数据 (Targets Path & Prompts & Floor Plan)
    #

    valid_groups_num = 0  # 有效任务组数
    failed_count = 0  # 失败次数统计
    task_contents = []
    prompts_content = []

    while valid_groups_num < groups_num:
        pool_size = len(grid_ctx.get("start_pool", []))

        if "start_pool" in grid_ctx and pool_size == 0:
            print("× 错误: 起点候选池为空, 无法生成任务！")
            break

        if pool_size > 0 and failed_count >= pool_size:
            print(f"× 错误: 池中 {pool_size} 个起点均已尝试, 无法生成更多任务组！")
            break

        # Targets Path
        print(f"正在生成第 {valid_groups_num + 1}/{groups_num} 组任务...")
        targets_path = generate_targets_path(cleaned_labels_data, targets_num, grid_ctx)

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            limit_str = f"{pool_size}" if pool_size > 0 else "?"
            print(f"× 任务组生成失败, 尝试重新生成！ (失败次数: {failed_count}/{limit_str})\n")
            continue

        valid_groups_num += 1
        print(f"✓ 成功生成第 {valid_groups_num}/{groups_num} 组有效任务！ (目标点数量: {len(targets_path) - 1})\n")

        task_contents.append(targets_path_to_txt(targets_path, start_id))

        # Floor Plan
        image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")
        items_id = {node["item"]["ins_id"] for node in targets_path if node["id"] != 0}

        temp_pickle_path = utils.plot_floor_plan(cleaned_labels_data, highlighted_ids=items_id)
        render_nav_plan(targets_path, temp_pickle_path, pickle_path, image_path, scene_name)
        os.unlink(temp_pickle_path)

        # Prompts
        prompts_content.append(generate_prompts(start_id, targets_path))
        start_id += 1

    #
    # 3. 写入数据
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
