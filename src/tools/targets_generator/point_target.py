#!/usr/bin/env python3

import argparse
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


class PointTarget:
    def __init__(self, labels_data, targets_num, grid_ctx):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

    def generate_targets_path(self):

        #
        # 1. 生成初始位置
        #

        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return []

        used_starts = self.grid_ctx.setdefault("used_starts", set())
        start_key = (round(start_pos[0], 2), round(start_pos[1], 2), round(start_pos[2], 2))
        if start_key in used_starts:
            return []

        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)

        #
        # 2. 回溯生成随机目标点序列
        #

        def backtrack(last_pos, depth):
            if depth == self.targets_num:
                return []

            for _ in range(100):
                cur_pos = self.generate_random_point()

                # Check 1: 位置安全检查
                if not utils.is_point_safe(cur_pos, all_bbox_ranges, self.grid_ctx):
                    continue

                # Check 2: 距离检查
                distance = float(np.linalg.norm(np.array(cur_pos) - np.array(last_pos)))
                if distance < 1.0 or distance > 10.0:
                    continue

                # Check 3: 地面支撑检查
                if not utils.check_ground_below(cur_pos, self.grid_ctx):
                    continue

                # Check 4: 扰动容差区域安全检查
                if not utils.is_disturb_zone_safe(cur_pos, [0.20, 0.20, 0.0], all_bbox_ranges, self.grid_ctx):
                    continue

                result = backtrack(cur_pos, depth + 1)
                if result is not None:
                    return [cur_pos] + result

            return None

        path_points = backtrack(start_pos, 0)

        if path_points is None:
            return []

        #
        # 3. 构造路径节点
        #

        start_node = {"id": 0, "pos": start_pos, "item": None}
        targets_path = [start_node]

        prev_pos = start_pos
        for i, cur_pos in enumerate(path_points):
            cur_yaw = self.calculate_target_yaw(prev_pos, cur_pos)

            node = {
                "id": i + 1,
                "pos": cur_pos,
                "yaw": cur_yaw,
                "disturb": [0.20, 0.20, 0.0],
            }
            targets_path.append(node)
            prev_pos = cur_pos

        #
        # 4. 路径去重 (基于位置哈希, 四舍五入到小数点后 2 位)
        #

        pos_key = tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in path_points)

        seen_orders = self.grid_ctx.setdefault("seen_orders", set())
        if pos_key in seen_orders:
            return []
        seen_orders.add(pos_key)
        used_starts.add(start_key)

        return targets_path

    def render_floor_plan(self, targets_path, base_pickle_path, final_pickle_path, image_path, scene_name):
        with open(base_pickle_path, "rb") as file:
            fig = pickle.load(file)

        ax = fig.axes[0]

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

        # 目标点编号标注 (无物体关联, 直接标在航点上)
        for node in targets_path:
            if node["id"] == 0:
                continue
            ax.text(
                node["pos"][0],
                node["pos"][1] + 0.3,
                f"{node['id']}",
                color="green",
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
        prompts = ["Group " + str(group_id)]

        for node in targets_path[1:]:
            x, y, z = node["pos"]
            prompts.append(f"Move to ({x:.2f}, {y:.2f}, {z:.2f})")

        return "\n".join(prompts)

    def generate_random_point(self):
        # 在 label bbox 的 xy 2D 并集范围内随机采样一个点
        height_range = utils.DEFAULT_HEIGHT_RANGE

        # label bbox 的 xy 并集边界 (首次计算后缓存)
        bounds = self.grid_ctx.get("label_xy_bounds")
        if bounds is None:
            xmin_all, xmax_all = float("inf"), float("-inf")
            ymin_all, ymax_all = float("inf"), float("-inf")
            for items in self.labels_data.values():
                for item in items:
                    xc, yc, _ = utils.get_bbox_coords(item["bbox"])
                    xmin_all = min(xmin_all, min(xc))
                    xmax_all = max(xmax_all, max(xc))
                    ymin_all = min(ymin_all, min(yc))
                    ymax_all = max(ymax_all, max(yc))
            bounds = (xmin_all, xmax_all, ymin_all, ymax_all)
            self.grid_ctx["label_xy_bounds"] = bounds

        x_min, x_max, y_min, y_max = bounds
        wx = random.uniform(x_min, x_max)
        wy = random.uniform(y_min, y_max)
        wz = random.uniform(*height_range)
        return [wx, wy, wz]

    @staticmethod
    def calculate_target_yaw(p1, p2):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return math.atan2(dy, dx)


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

    generator = PointTarget(cleaned_labels_data, targets_num, grid_ctx)

    valid_groups_num = 0
    failed_count = 0
    task_contents = []
    prompts_content = []

    pbar = None
    total_attempts = None
    error_msg = ""

    while valid_groups_num < groups_num:
        if "start_pool" in grid_ctx and len(grid_ctx["start_pool"]) == 0:
            error_msg = "× 错误: 起点候选池为空, 无法生成任务！\n"
            break

        if total_attempts is not None and failed_count >= total_attempts:
            error_msg = (
                f"× 错误: 起点候选池 {len(grid_ctx['start_pool'])} 个起点经 "
                f"{utils.DEFAULT_START_POOL_ROUNDS} 轮循环均已尝试, 无法生成更多任务组！\n"
            )
            break

        targets_path = generator.generate_targets_path()

        if pbar is None:
            pool_size = len(grid_ctx.get("start_pool", []))
            if pool_size == 0:
                error_msg = "× 错误: 起点候选池为空, 无法生成任务！\n"
                break
            total_attempts = pool_size * utils.DEFAULT_START_POOL_ROUNDS
            pbar = tqdm(
                total=groups_num,
                desc="[Point Target]",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
            )

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            pbar.set_postfix({"失败次数": f"{failed_count}/{total_attempts}"})
            continue

        valid_groups_num += 1
        pbar.update(1)
        pbar.set_postfix({"失败次数": f"{failed_count}/{total_attempts}"})

        task_contents.append(utils.targets_path_to_txt(targets_path, start_id))

        # Floor Plan
        image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")

        temp_pickle_path = utils.plot_floor_plan(cleaned_labels_data)
        generator.render_floor_plan(targets_path, temp_pickle_path, pickle_path, image_path, scene_name)
        os.unlink(temp_pickle_path)

        # Prompts
        prompts_content.append(generator.generate_raw_prompts(start_id, targets_path))
        start_id += 1

    if pbar is not None:
        pbar.close()
    if error_msg:
        print(error_msg)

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
