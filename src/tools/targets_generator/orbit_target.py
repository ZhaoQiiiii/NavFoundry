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
from tqdm import tqdm

import utils

# 环绕飞行参数
ORBIT_RADIUS_OFFSET = 2.0  # 环绕半径偏移 (叠加在 bbox 对角线半长之上)
ORBIT_HEIGHT_OFFSET = 0.5  # 期望高度偏移 (叠加在 bbox 中心高度之上)
START_ANGLE_ATTEMPTS = 24  # 起始位置采样尝试次数


class OrbitTarget:
    def __init__(self, labels_data, targets_num, grid_ctx):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

    def generate_targets_path(self):
        labels_data_buffer = copy.deepcopy(self.labels_data)

        #
        # 1. 展平 items + 过滤已使用
        #

        all_items = []
        for label, items in labels_data_buffer.items():
            for item in items:
                all_items.append((label, item))

        used_ids = self.grid_ctx.setdefault("used_item_ids", set())
        unused_items = [x for x in all_items if x[1]["ins_id"] not in used_ids]

        # 优先未使用 item, 兜底全量
        candidates_pool = unused_items if unused_items else all_items
        candidates = candidates_pool.copy()
        random.shuffle(candidates)

        #
        # 2. 遍历候选物体, 尝试生成有效环绕路径
        #

        for label, item in candidates:
            item_id = item["ins_id"]
            bbox = item["bbox"]
            center_x, center_y, center_z = utils.get_bbox_center(bbox)
            x_coords, y_coords, _ = utils.get_bbox_coords(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            disturb = utils.calc_disturb(item)

            #
            # 2a. 生成环绕航点
            #

            orbit_radius = max(size_x, size_y) / 2.0 + ORBIT_RADIUS_OFFSET
            height_range = utils.DEFAULT_HEIGHT_RANGE
            target_z = float(np.clip(center_z + ORBIT_HEIGHT_OFFSET, *height_range))

            angle_offset = random.uniform(0, 2 * math.pi)

            raw_waypoints = []
            for i in range(self.targets_num):
                theta = angle_offset + 2.0 * math.pi * i / self.targets_num
                wp_x = center_x + orbit_radius * math.cos(theta)
                wp_y = center_y + orbit_radius * math.sin(theta)
                wp_pos = [wp_x, wp_y, target_z]
                # 朝向始终指向物体中心
                wp_yaw = math.atan2(center_y - wp_y, center_x - wp_x)

                raw_waypoints.append(
                    {
                        "pos": wp_pos,
                        "yaw": wp_yaw,
                        "theta": theta,
                    }
                )

            #
            # 2b. 逐航点安全检查
            #

            valid_waypoints = []
            for wp in raw_waypoints:
                wp_pos = wp["pos"]

                # Check 1: 观测点安全检查
                if not utils.is_point_safe(wp_pos, self.grid_ctx, labels_data_buffer, ignore_ins_id=item_id):
                    continue

                # Check 2: 扰动容差区域安全检查
                if not utils.is_disturb_zone_safe(
                    wp_pos, disturb, self.grid_ctx, labels_data_buffer, ignore_ins_id=item_id
                ):
                    continue

                # Check 3: 可视性检查
                if not utils.check_visibility(wp_pos, item, self.grid_ctx):
                    continue

                valid_waypoints.append(wp)

            if len(valid_waypoints) < self.targets_num:
                continue  # 安全航点不足, 换下一个物体

            #
            # 2c. 采样起始位置 (在环绕圆上, 与航点保持角度分离)
            #

            start_pos = self.sample_orbit_start(
                (center_x, center_y, center_z),
                orbit_radius,
                target_z,
                valid_waypoints,
                disturb,
                labels_data_buffer,
                item_id,
            )

            if start_pos is None:
                continue  # 无安全起始位置, 换下一个物体

            #
            # 2d. 构造路径节点
            #

            start_node = {"id": 0, "pos": start_pos, "item": None}
            targets_path = [start_node]

            for i, wp in enumerate(valid_waypoints):
                node = {
                    "id": i + 1,
                    "pos": wp["pos"],
                    "yaw": wp["yaw"],
                    "item": {"label": label, "ins_id": item_id, "bbox": bbox},
                    "disturb": disturb,
                }
                targets_path.append(node)

            #
            # 2e. 路径去重 (渐进式: 优先物品集合互斥 → 降级仅要求顺序不同)
            #

            item_order = tuple(node["item"]["ins_id"] for node in targets_path if node["item"] is not None)
            item_set = frozenset(item_order)

            # 顺序去重: 完全相同的访问序列 → 拒绝
            seen_orders = self.grid_ctx.setdefault("seen_orders", set())
            if item_order in seen_orders:
                return []
            seen_orders.add(item_order)

            # 集合去重: 相同物品集合 → 渐进式拒绝
            used_item_sets = self.grid_ctx.setdefault("used_item_sets", set())
            if item_set in used_item_sets:
                strict_failures = self.grid_ctx.get("strict_failures", 0)
                pool_size = len(self.grid_ctx.get("start_pool", []))
                # 环绕模式没有 start_pool, 用 3 做兜底
                strict_limit = max(pool_size // 2, 3) if pool_size > 0 else 3
                if strict_failures < strict_limit:
                    self.grid_ctx["strict_failures"] = strict_failures + 1
                    return []
            else:
                used_item_sets.add(item_set)
                self.grid_ctx["strict_failures"] = 0

            # 标记已使用的 item (所有去重检查通过后才标记)
            used_ids.add(item_id)

            return targets_path

        return []

    def sample_orbit_start(self, center, orbit_radius, target_z, waypoints, disturb, labels_data, item_id):
        # 在环绕圆上采样一个安全的起始位置 (与已有航点保持足够角度分离)

        wp_angles = {wp["theta"] % (2 * math.pi) for wp in waypoints}

        for _ in range(START_ANGLE_ATTEMPTS):
            test_angle = random.uniform(0, 2 * math.pi)

            # 与最近航点至少间隔半个航点扇区
            min_sep = math.pi / max(len(waypoints), 1)
            too_close = False
            for wa in wp_angles:
                diff = abs(test_angle - wa)
                diff = min(diff, 2 * math.pi - diff)
                if diff < min_sep:
                    too_close = True
                    break
            if too_close:
                continue

            test_pos = [
                center[0] + orbit_radius * math.cos(test_angle),
                center[1] + orbit_radius * math.sin(test_angle),
                target_z,
            ]

            if not utils.is_point_safe(test_pos, self.grid_ctx, labels_data, ignore_ins_id=item_id):
                continue
            if not utils.is_disturb_zone_safe(test_pos, disturb, self.grid_ctx, labels_data, ignore_ins_id=item_id):
                continue

            return test_pos

        return None

    def render_floor_plan(self, targets_path, base_pickle_path, final_pickle_path, image_path, scene_name):
        with open(base_pickle_path, "rb") as file:
            fig = pickle.load(file)

        ax = fig.axes[0]

        # 提取环绕几何信息 (从航点推算圆心与半径)
        if len(targets_path) > 1:
            wp_positions = [np.array(node["pos"][:2]) for node in targets_path if node["id"] != 0]
            if wp_positions:
                orbit_center_2d = np.mean(wp_positions, axis=0)
                orbit_radius = float(np.mean([np.linalg.norm(p - orbit_center_2d) for p in wp_positions]))
                # 环绕路径圆 (虚线)
                circle_theta = np.linspace(0, 2 * np.pi, 200)
                circle_x = orbit_center_2d[0] + orbit_radius * np.cos(circle_theta)
                circle_y = orbit_center_2d[1] + orbit_radius * np.sin(circle_theta)
                ax.plot(
                    circle_x,
                    circle_y,
                    color="blue",
                    linestyle=":",
                    alpha=0.5,
                    linewidth=1.0,
                    zorder=100,
                    label="orbit",
                )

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
            if i > 0:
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
                    zorder=500,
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

        # Items (ellipse markers + id labels)
        for node in targets_path:
            if node["id"] == 0:
                continue

            center_x, center_y, _ = utils.get_bbox_center(node["item"]["bbox"])

            width, height, angle = 0.8, 0.5, 0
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

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(
            by_label.values(),
            by_label.keys(),
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0.0,
        )

        plt.savefig(image_path, dpi=300, bbox_inches="tight")

        with open(final_pickle_path, "wb") as file:
            pickle.dump(fig, file)

        plt.close(fig)

    def generate_raw_prompts(self, group_id, targets_path):

        def _yaw_to_direction(deg):
            deg = deg % 360
            if 30 < deg <= 60:
                return "front-left"
            elif 60 < deg <= 120:
                return "left"
            elif 120 < deg <= 150:
                return "rear-left"
            elif 150 < deg <= 210:
                return "rear"
            elif 210 < deg <= 240:
                return "rear-right"
            elif 240 < deg <= 300:
                return "right"
            elif 300 < deg <= 330:
                return "front-right"
            else:
                return "front"

        item_label = targets_path[1]["item"]["label"]
        item_id = targets_path[1]["item"]["ins_id"]
        total = len(targets_path) - 1

        prompts = ["Group " + str(group_id)]
        for i in range(1, len(targets_path)):
            yaw_deg = math.degrees(targets_path[i]["yaw"])
            direction = _yaw_to_direction(yaw_deg)
            prompts.append(f"Orbit around {item_label} #{item_id} ({i}/{total}) from the {direction}")

        return "\n".join(prompts)


def main():
    parser = argparse.ArgumentParser()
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

    scene_name = os.path.basename(os.path.normpath(scene_path))
    labels_file = os.path.join(scene_path, "labels.json")
    tasks_file = os.path.join(tasks_path, "all_tasks.txt")
    prompts_file = os.path.join(tasks_path, "prompts.txt")

    if os.path.exists(tasks_path):
        shutil.rmtree(tasks_path)
    os.makedirs(tasks_path)

    if not os.path.exists(labels_file):
        print(f"错误: labels.json 不存在: {labels_file}")
        sys.exit(1)

    grid_ctx = utils.load_occ_grid(scene_path)
    labels_data = utils.read_labels_data(labels_file)
    cleaned_labels_data = utils.clean_labels_data(labels_data)

    #
    # 2. 生成任务组数据
    #

    generator = OrbitTarget(cleaned_labels_data, targets_num, grid_ctx)

    valid_groups_num = 0
    failed_count = 0
    task_contents = []
    prompts_content = []

    # 环绕模式的失败上限: 基于可用物体数量
    all_items_count = sum(len(items) for items in cleaned_labels_data.values())
    max_failed_attempts = max(all_items_count * 3, 30)

    pbar = tqdm(
        total=groups_num,
        desc="[Orbit Target]",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
    )

    while valid_groups_num < groups_num:
        if failed_count >= max_failed_attempts:
            tqdm.write(f"× 错误: 连续失败 {failed_count} 次, 已无可用物体生成环绕任务！\n")
            break

        targets_path = generator.generate_targets_path()

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            pbar.set_postfix({"尝试次数": f"{failed_count}/{max_failed_attempts}"})
            continue

        valid_groups_num += 1
        pbar.update(1)
        item_info = targets_path[1]["item"]
        pbar.set_postfix(
            {
                "尝试次数": f"{failed_count}/{max_failed_attempts}",
                "目标": f"{item_info['label']}#{item_info['ins_id']}",
            }
        )

        task_contents.append(utils.targets_path_to_txt(targets_path, start_id))

        # Floor Plan
        image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")
        items_id = {node["item"]["ins_id"] for node in targets_path if node["id"] != 0}

        temp_pickle_path = utils.plot_floor_plan(cleaned_labels_data, highlighted_ids=items_id)
        generator.render_floor_plan(targets_path, temp_pickle_path, pickle_path, image_path, scene_name)
        os.unlink(temp_pickle_path)

        # Prompts
        prompts_content.append(generator.generate_raw_prompts(start_id, targets_path))
        start_id += 1

    pbar.close()

    #
    # 3. 写入数据
    #

    tasks_contents = "\n".join(task_contents) + "\n"
    with open(tasks_file, "w", encoding="utf-8") as f:
        f.write(tasks_contents)

    prompts_content = "\n".join(prompts_content) + "\n"
    with open(prompts_file, "w", encoding="utf-8") as f:
        f.write(prompts_content)


if __name__ == "__main__":
    main()
