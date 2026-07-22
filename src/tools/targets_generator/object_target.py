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
import utils
from matplotlib.patches import FancyArrowPatch
from tqdm import tqdm


class ObjectTarget:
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

        #
        # 2. 展平 items + 单趟回溯 (按全局使用频率软排序, 低频优先)
        #

        all_items = []
        for label, items in self.labels_data.items():
            for item in items:
                all_items.append((label, item))

        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)

        min_dist, max_dist = utils.calc_distance_constraints(self.grid_ctx)

        def backtrack(candidates_pool, last_pos, selected_set, depth):
            if depth == self.targets_num:
                return []

            candidates = candidates_pool.copy()

            # 低频优先排序: item 被成功选入路径的次数越少, 排在越前面
            usage_count = self.grid_ctx.setdefault("item_usage_count", {})

            def usage_key(x):
                cnt = usage_count.get(x[1]["ins_id"], 0)
                return cnt + random.random() * 0.5

            candidates.sort(key=usage_key)

            for label, item in candidates:
                item_id = item["ins_id"]
                if item_id in selected_set:
                    continue

                # Check 1: 位置简单检查
                if utils.check_bbox_inside(last_pos, item["bbox"]):
                    continue

                # 计算目标点位置
                cur_pos = self.calculate_target_pos(last_pos, item)
                if cur_pos is None:
                    continue

                # Check 2: 距离检查
                distance = float(np.linalg.norm(np.array(cur_pos) - np.array(last_pos)))
                if distance < min_dist or distance > max_dist:
                    continue

                # Check 3: 地面支撑检查
                if not utils.check_ground_below(cur_pos, self.grid_ctx):
                    continue

                # Check 4: 目标点安全检查
                other_bboxes = [b for b in all_bbox_ranges if b["ins_id"] != item_id]
                if not utils.is_point_safe(cur_pos, other_bboxes, self.grid_ctx):
                    continue

                # Check 5: 扰动容差区域安全检查
                cur_disturb = utils.calc_disturb(item)
                if not utils.is_disturb_zone_safe(cur_pos, cur_disturb, other_bboxes, self.grid_ctx):
                    continue

                # Check 6: 可视性检查 (最昂贵, 放最后剪枝)
                if not utils.check_visibility(cur_pos, item, self.grid_ctx):
                    continue

                result = backtrack(candidates_pool, cur_pos, selected_set | {item_id}, depth + 1)
                if result is not None:
                    return [(label, item, cur_pos)] + result

            return None

        # 单趟回溯: 全量池按使用频率软排序, 低频物体优先, 逐位置优雅回退
        path = backtrack(all_items, start_pos, set(), 0)

        if path is None:
            return []

        #
        # 3. 构造路径节点
        #

        start_node = {"id": 0, "pos": start_pos, "item": None}
        targets_path = [start_node]

        for i, (label, item, cur_pos) in enumerate(path):
            cur_center = utils.get_bbox_center(item["bbox"])
            cur_yaw = self.calculate_target_yaw(cur_pos, [cur_center[0], cur_center[1]])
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
        # 4. 路径去重 (渐进式: 优先物品集合互斥 → 降级仅要求顺序不同)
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
            strict_limit = max(pool_size // 2, 3)
            if strict_failures < strict_limit:
                self.grid_ctx["strict_failures"] = strict_failures + 1
                return []
        else:
            used_item_sets.add(item_set)
            self.grid_ctx["strict_failures"] = 0

        # 累加使用频率 (所有去重检查通过后才计数)
        usage_count = self.grid_ctx.setdefault("item_usage_count", {})
        for label, item, _ in path:
            ins_id = item["ins_id"]
            usage_count[ins_id] = usage_count.get(ins_id, 0) + 1
            # 同 label 下的其他 items 也降频, 促进标签多样性
            for other in self.labels_data.get(label, []):
                oid = other["ins_id"]
                if oid != ins_id:
                    usage_count[oid] = usage_count.get(oid, 0) + 1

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
            prompts.append(f"Move to the {direction} {next_label} #{next_id}")

        return "\n".join(prompts)

    @staticmethod
    def calculate_target_pos(cur_pos, item):
        # 计算物体的观测目标点

        height_range = utils.DEFAULT_HEIGHT_RANGE
        offset_pos = 0.5
        max_obs_dist = 2.0

        bbox = item["bbox"]
        x_range, y_range, z_range = utils.get_bbox_coords(bbox)
        x_min, x_max = min(x_range), max(x_range)
        y_min, y_max = min(y_range), max(y_range)
        z_min, z_max = min(z_range), max(z_range)

        next_center = utils.get_bbox_center(bbox)

        cur_pos_2d = np.array([cur_pos[0], cur_pos[1]], dtype=np.float64)
        next_center_2d = np.array([next_center[0], next_center[1]], dtype=np.float64)

        segment_vec = next_center_2d - cur_pos_2d
        segment_len = float(np.linalg.norm(segment_vec))

        if segment_len < 1e-6:
            return None

        segment_dir = segment_vec / segment_len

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

        width = x_max - x_min
        depth = y_max - y_min
        diag_dist_2d = math.sqrt(width**2 + depth**2)
        dist_desired = (diag_dist_2d / 2.0) + offset_pos

        dist_intersect_to_center = segment_len - closest_t
        back_off_dist = min(dist_desired - dist_intersect_to_center, max_obs_dist)

        target_t = float(np.clip(closest_t - back_off_dist, 0.0, closest_t))
        target_pos_2d = cur_pos_2d + target_t * segment_dir

        if float(np.linalg.norm(target_pos_2d - cur_pos_2d)) < 1e-6:
            return None

        mean_z = (z_min + z_max) / 2.0
        target_z = float(np.clip(mean_z, *height_range))

        return [float(target_pos_2d[0]), float(target_pos_2d[1]), target_z]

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
    raw_labels, viz_labels = utils.clean_labels_data(labels_data)

    #
    # 2. 生成任务组数据
    #

    generator = ObjectTarget(raw_labels, targets_num, grid_ctx)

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
                desc="[Object Target]",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
            )

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            pbar.set_postfix(
                {
                    "失败次数": f"{failed_count}/{total_attempts}",
                    "起点轮次": f"{grid_ctx.get('start_pool_round', 1)}/{utils.DEFAULT_START_POOL_ROUNDS}",
                }
            )
            continue

        valid_groups_num += 1
        pbar.update(1)
        pbar.set_postfix(
            {
                "失败次数": f"{failed_count}/{total_attempts}",
                "起点轮次": f"{grid_ctx.get('start_pool_round', 1)}/{utils.DEFAULT_START_POOL_ROUNDS}",
            }
        )

        task_contents.append(utils.targets_path_to_txt(targets_path, start_id))

        # Floor Plan
        items_id = {node["item"]["ins_id"] for node in targets_path if node["id"] != 0}

        image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")

        merged_viz = utils.merge_labels(viz_labels, raw_labels, items_id)
        temp_pickle_path = utils.plot_floor_plan(merged_viz, highlighted_ids=items_id)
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
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
