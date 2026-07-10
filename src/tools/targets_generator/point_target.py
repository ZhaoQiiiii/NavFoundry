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

# 随机目标点参数
DEFAULT_STEP_RANGE = (1.0, 10.0)  # 相邻目标点距离范围 (m)
DEFAULT_DISTURB = [0.10, 0.10, 0.0]  # 固定扰动容差 (无物体 bbox 可依赖)
MAX_ATTEMPTS_PER_STEP = 50  # 每步随机采样最大尝试次数


class PointTarget:
    def __init__(self, labels_data, targets_num, grid_ctx):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

    @staticmethod
    def _random_point_in_scene(grid_ctx):
        """在场景自由空间中随机采样一个点 (不检查距离, 供内部调用)."""
        origin = grid_ctx["origin"]
        res = grid_ctx["resolution"]
        dims = grid_ctx["dims"]
        nx, ny, _ = dims
        height_range = utils.DEFAULT_HEIGHT_RANGE

        x_min = origin[0]
        x_max = origin[0] + nx * res
        y_min = origin[1]
        y_max = origin[1] + ny * res

        wx = random.uniform(x_min, x_max)
        wy = random.uniform(y_min, y_max)
        wz = random.uniform(*height_range)
        return [wx, wy, wz]

    def _sample_next_point(self, last_pos):
        """在自由空间中为给定前驱点随机采一个满足距离+安全约束的目标点."""
        for _ in range(MAX_ATTEMPTS_PER_STEP):
            cur_pos = self._random_point_in_scene(self.grid_ctx)

            # Check 1: 位置安全检查 (膨胀栅格 + label bbox)
            if not utils.is_point_safe(cur_pos, self.grid_ctx, self.labels_data):
                continue

            # Check 2: 距离检查
            distance = float(np.linalg.norm(np.array(cur_pos) - np.array(last_pos)))
            if distance < DEFAULT_STEP_RANGE[0] or distance > DEFAULT_STEP_RANGE[1]:
                continue

            # Check 3: 扰动容差区域安全检查
            if not utils.is_disturb_zone_safe(cur_pos, DEFAULT_DISTURB, self.grid_ctx, self.labels_data):
                continue

            return cur_pos

        return None

    def generate_targets_path(self):
        labels_data_buffer = copy.deepcopy(self.labels_data)

        #
        # 1. 生成初始位置
        #

        start_pos = utils.sample_start_position(self.grid_ctx, labels_data_buffer)
        if start_pos is None:
            return []

        #
        # 2. 回溯生成随机目标点序列
        #

        def backtrack(last_pos, depth):
            if depth == self.targets_num:
                return []

            for _ in range(MAX_ATTEMPTS_PER_STEP):
                cur_pos = self._sample_next_point(last_pos)
                if cur_pos is None:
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
                "disturb": list(DEFAULT_DISTURB),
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

            next_id = targets_path[i + 1]["id"]
            prompts.append(f"Move to the {direction} waypoint #{next_id}")

        return "\n".join(prompts)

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

    while valid_groups_num < groups_num:
        if "start_pool" in grid_ctx and len(grid_ctx["start_pool"]) == 0:
            (tqdm.write if pbar else print)("× 错误: 起点候选池为空, 无法生成任务！\n")
            break

        if total_attempts is not None and failed_count >= total_attempts:
            tqdm.write(
                f"× 错误: 起点候选池 {len(grid_ctx['start_pool'])} 个起点经 "
                f"{utils.DEFAULT_START_POOL_ROUNDS} 轮循环均已尝试, 无法生成更多任务组！\n"
            )
            break

        targets_path = generator.generate_targets_path()

        if pbar is None:
            pool_size = len(grid_ctx.get("start_pool", []))
            if pool_size == 0:
                print("× 错误: 起点候选池为空, 无法生成任务！\n")
                break
            total_attempts = pool_size * utils.DEFAULT_START_POOL_ROUNDS
            pbar = tqdm(
                total=groups_num,
                desc="[Point Target]",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
            )

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            cur_round = grid_ctx.get("start_pool_round", 1)
            pbar.set_postfix(
                {
                    "尝试次数": f"{failed_count}/{total_attempts}",
                    "轮次": f"{cur_round}/{utils.DEFAULT_START_POOL_ROUNDS}",
                }
            )
            continue

        valid_groups_num += 1
        pbar.update(1)
        cur_round = grid_ctx.get("start_pool_round", 1)
        pbar.set_postfix(
            {
                "尝试次数": f"{failed_count}/{total_attempts}",
                "轮次": f"{cur_round}/{utils.DEFAULT_START_POOL_ROUNDS}",
            }
        )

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
