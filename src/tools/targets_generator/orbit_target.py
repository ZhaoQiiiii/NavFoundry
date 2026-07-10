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
DEFAULT_ORBIT_RADIUS_OFFSET = 2.0  # 环绕半径偏移
DEFAULT_ORBIT_HEIGHT_OFFSET = 0.5  # 期望高度偏移
DEFAULT_ORBIT_POINTS = 8  # 默认环绕圆上的航点数
DEFAULT_MIN_ORBIT_WAYPOINTS = 4  # 最少有效航点数


class OrbitTarget:
    def __init__(self, labels_data, grid_ctx, orbit_points=DEFAULT_ORBIT_POINTS):
        self.labels_data = labels_data
        self.grid_ctx = grid_ctx
        self.orbit_points = orbit_points
        self.orbit_candidates = []

    def select_orbit_items(self):
        # 读取 items
        labels_data_buffer = copy.deepcopy(self.labels_data)
        all_items = []
        for label, items in labels_data_buffer.items():
            for item in items:
                all_items.append((label, item))

        # 遍历所有 items
        candidates = []
        for label, item in all_items:
            item_id = item["ins_id"]
            bbox = item["bbox"]
            center_x, center_y, center_z = utils.get_bbox_center(bbox)
            x_coords, y_coords, _ = utils.get_bbox_coords(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            disturb = utils.calc_disturb(item)

            # 生成环绕航点
            orbit_radius = max(size_x, size_y) / 2.0 + DEFAULT_ORBIT_RADIUS_OFFSET
            height_range = utils.DEFAULT_HEIGHT_RANGE
            target_z = float(np.clip(center_z + DEFAULT_ORBIT_HEIGHT_OFFSET, *height_range))

            angle_offset = random.uniform(0, 2 * math.pi)
            raw_waypoints = []
            for i in range(self.orbit_points):
                theta = angle_offset + 2.0 * math.pi * i / self.orbit_points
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

            # 航点安全检查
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

                valid_waypoints.append(wp)

            if len(valid_waypoints) >= DEFAULT_MIN_ORBIT_WAYPOINTS:
                candidates.append(
                    {
                        "label": label,
                        "item": item,
                        "waypoints": valid_waypoints,
                        "disturb": disturb,
                    }
                )

        random.shuffle(candidates)
        self.orbit_candidates = candidates

    def generate_targets_path(self):
        labels_data_buffer = copy.deepcopy(self.labels_data)
        used_ids = self.grid_ctx.setdefault("used_item_ids", set())

        # 优先未使用物体, 兜底全量
        unused = [c for c in self.orbit_candidates if c["item"]["ins_id"] not in used_ids]
        pick_pool = unused if unused else self.orbit_candidates

        #
        # 1. 遍历候选, 尝试生成有效环绕路径
        #

        for candidate in pick_pool:
            label = candidate["label"]
            item = candidate["item"]
            item_id = item["ins_id"]
            valid_waypoints = candidate["waypoints"]
            disturb = candidate["disturb"]

            #
            # 1a. 去重检查 (在消耗起点前先做, 避免浪费)
            #

            item_order = tuple(item_id for _ in valid_waypoints)
            item_set = frozenset(item_order)

            seen_orders = self.grid_ctx.setdefault("seen_orders", set())
            if item_order in seen_orders:
                continue

            used_item_sets = self.grid_ctx.setdefault("used_item_sets", set())
            if item_set in used_item_sets:
                strict_failures = self.grid_ctx.get("strict_failures", 0)
                pool_size = len(self.grid_ctx.get("start_pool", []))
                strict_limit = max(pool_size // 2, 3) if pool_size > 0 else 3
                if strict_failures < strict_limit:
                    self.grid_ctx["strict_failures"] = strict_failures + 1
                    continue
            else:
                used_item_sets.add(item_set)
                self.grid_ctx["strict_failures"] = 0

            #
            # 1b. 采样起始位置 (复用 utils)
            #

            start_pos = utils.sample_start_position(self.grid_ctx, labels_data_buffer)
            if start_pos is None:
                return []

            #
            # 1c. 找离起点最近的航点, 以此作为第一个目标点, 其余保持环绕顺序
            #

            nearest_idx = 0
            nearest_dist = float("inf")
            for i, wp in enumerate(valid_waypoints):
                d = float(np.linalg.norm(np.array(wp["pos"]) - np.array(start_pos)))
                if d < nearest_dist:
                    nearest_dist = d
                    nearest_idx = i

            reordered = valid_waypoints[nearest_idx:] + valid_waypoints[:nearest_idx]

            #
            # 1d. 构造路径节点
            #

            start_node = {"id": 0, "pos": start_pos, "item": None}
            targets_path = [start_node]

            for i, wp in enumerate(reordered):
                node = {
                    "id": i + 1,
                    "pos": wp["pos"],
                    "yaw": wp["yaw"],
                    "item": {"label": label, "ins_id": item_id, "bbox": item["bbox"]},
                    "disturb": disturb,
                }
                targets_path.append(node)

            #
            # 1e. 注册去重 + 标记已使用
            #

            seen_orders.add(item_order)
            used_ids.add(item_id)

            return targets_path

        return []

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
        start_yaw = 0.0
        prompts = ["Group " + str(group_id)]

        for i in range(len(targets_path) - 1):
            cur_yaw = math.degrees(start_yaw if i == 0 else targets_path[i]["yaw"])
            next_yaw = math.degrees(targets_path[i + 1]["yaw"])
            yaw_diff = (next_yaw - cur_yaw + 180) % 360 - 180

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
            else:
                direction = "rear"

            next_id = targets_path[i + 1]["item"]["ins_id"]
            next_label = targets_path[i + 1]["item"]["label"]
            prompts.append(f"Orbit around {next_label} #{next_id} to the {direction}")

        return "\n".join(prompts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups-num", type=int, required=True, help="任务组数量")
    parser.add_argument("--scene-path", required=True, help="场景目录")
    parser.add_argument("--tasks-path", required=True, help="任务输出目录")
    parser.add_argument("--start-id", type=int, required=True, help="起始任务组编号")
    args = parser.parse_args()

    groups_num = args.groups_num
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
    # 2. 寻找所有适合环绕的物体
    #

    generator = OrbitTarget(cleaned_labels_data, grid_ctx)
    generator.select_orbit_items()

    if not generator.orbit_candidates:
        print("× 错误: 场景中没有适合环绕的物体！")
        sys.exit(1)

    total_candidates = len(generator.orbit_candidates)
    print(f"预扫描完成: {total_candidates} 个物体适合环绕 (最少需 {DEFAULT_MIN_ORBIT_WAYPOINTS} 个有效航点)")

    #
    # 3. 生成任务组数据
    #

    valid_groups_num = 0
    failed_count = 0
    task_contents = []
    prompts_content = []

    max_failed_attempts = max(total_candidates * 3, 30)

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

        if not targets_path:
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
    # 4. 写入数据
    #

    tasks_contents = "\n".join(task_contents) + "\n"
    with open(tasks_file, "w", encoding="utf-8") as f:
        f.write(tasks_contents)

    prompts_content = "\n".join(prompts_content) + "\n"
    with open(prompts_file, "w", encoding="utf-8") as f:
        f.write(prompts_content)


if __name__ == "__main__":
    main()
