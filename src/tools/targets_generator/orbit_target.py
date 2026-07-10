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

DEFAULT_ORBIT_RADIUS_OFFSET = 1.0  # 椭圆外扩距离 (m)
ORBIT_ARC_SPAN_DEG = 180.0  # 环视角度跨度 (度) (0~360)
ORBIT_WAYPOINT_SPACING = 2.0  # 相邻航点期望弧长 (m) → 自适应数量
ORBIT_MIN_WAYPOINTS = 4  # 最少有效航点数
ORBIT_MAX_WAYPOINTS = 12  # 最多航点数
ORBIT_ARC_SAMPLES = 64  # 弧长积分细分数


class OrbitTarget:
    def __init__(self, labels_data, grid_ctx):
        self.labels_data = labels_data
        self.grid_ctx = grid_ctx

    def generate_targets_path(self):

        #
        # 1. 采样起始位置 (先采起点, 再由起点决定基准点)
        #

        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return []

        #
        # 2. 展平 items + 过滤已使用
        #

        all_items = []
        for label, items in self.labels_data.items():
            for item in items:
                all_items.append((label, item))

        used_ids = self.grid_ctx.setdefault("used_item_ids", set())
        unused_items = [x for x in all_items if x[1]["ins_id"] not in used_ids]

        # 优先未使用 item, 兜底全量
        candidates_pool = unused_items if unused_items else all_items
        candidates = candidates_pool.copy()
        random.shuffle(candidates)

        #
        # 3. 遍历候选物体, 尝试生成有效环视弧
        #

        arc_span = math.radians(ORBIT_ARC_SPAN_DEG)

        for label, item in candidates:
            item_id = item["ins_id"]
            bbox = item["bbox"]
            center_x, center_y, center_z = utils.get_bbox_center(bbox)
            x_coords, y_coords, _ = utils.get_bbox_coords(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            disturb = utils.calc_disturb(item)

            # 椭圆半径 (物体越长条越贴合, 方正则退化为圆)
            radius_x = size_x / 2.0 + DEFAULT_ORBIT_RADIUS_OFFSET
            radius_y = size_y / 2.0 + DEFAULT_ORBIT_RADIUS_OFFSET
            target_z = float(np.clip(center_z, *[0.5, 2.0]))  # 高度约束

            # 基准点: 起点→中心方向 对应的椭圆参数角
            phi = math.atan2(start_pos[1] - center_y, start_pos[0] - center_x)
            t_entry = math.atan2(radius_x * math.sin(phi), radius_y * math.cos(phi))

            # 自适应航点数 (由弧长决定)
            arc_len = self._ellipse_arc_length(radius_x, radius_y, t_entry, arc_span)
            n_points = int(
                np.clip(round(arc_len / ORBIT_WAYPOINT_SPACING) + 1, ORBIT_MIN_WAYPOINTS, ORBIT_MAX_WAYPOINTS)
            )

            # 两个方向各生成弧, 取有效连续段更长的一侧
            best_segment = []
            for sign in (1, -1):
                arc_wps = self._generate_arc(
                    center_x, center_y, radius_x, radius_y, t_entry, sign, arc_span, n_points, target_z
                )
                valid_flags = [self._check_waypoint(wp["pos"], item, item_id, disturb) for wp in arc_wps]
                segment = self._longest_valid_segment(arc_wps, valid_flags)
                if len(segment) > len(best_segment):
                    best_segment = segment

            if len(best_segment) < ORBIT_MIN_WAYPOINTS:
                continue  # 有效连续航点不足, 换下一个物体

            # 去重检查
            item_order = tuple(item_id for _ in best_segment)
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

            # 构造路径节点 (基准点为第一个目标点)
            start_node = {"id": 0, "pos": start_pos, "item": None}
            targets_path = [start_node]

            for i, wp in enumerate(best_segment):
                node = {
                    "id": i + 1,
                    "pos": wp["pos"],
                    "yaw": wp["yaw"],
                    "item": {"label": label, "ins_id": item_id, "bbox": bbox},
                    "disturb": disturb,
                }
                targets_path.append(node)

            # 注册去重 + 标记已使用
            seen_orders.add(item_order)
            used_ids.add(item_id)

            return targets_path

        return []

    @staticmethod
    def _ellipse_arc_length(rx, ry, t0, span, samples=ORBIT_ARC_SAMPLES):
        # 数值积分椭圆弧长 (t0 起, 扫过 span 弧度)
        total = 0.0
        dt = span / samples
        prev = None
        for i in range(samples + 1):
            t = t0 + dt * i
            p = (rx * math.cos(t), ry * math.sin(t))
            if prev is not None:
                total += math.hypot(p[0] - prev[0], p[1] - prev[1])
            prev = p
        return total

    @staticmethod
    def _generate_arc(cx, cy, rx, ry, t_entry, sign, span, n_points, target_z):
        # 从基准角 t_entry 沿 sign 方向扫过 span 弧度, 闭区间取 n_points 个航点
        arc_wps = []
        for i in range(n_points):
            t = t_entry + sign * span * i / (n_points - 1)
            wp_x = cx + rx * math.cos(t)
            wp_y = cy + ry * math.sin(t)
            wp_pos = [wp_x, wp_y, target_z]
            # 朝向始终指向物体中心
            wp_yaw = math.atan2(cy - wp_y, cx - wp_x)
            arc_wps.append({"pos": wp_pos, "yaw": wp_yaw, "theta": t})
        return arc_wps

    def _check_waypoint(self, wp_pos, item, item_id, disturb):
        # 逐航点四重安全检查
        if not utils.is_point_safe(wp_pos, self.grid_ctx, self.labels_data, ignore_ins_id=item_id):
            return False
        if not utils.check_ground_below(wp_pos, self.grid_ctx):
            return False
        if not utils.is_disturb_zone_safe(wp_pos, disturb, self.grid_ctx, self.labels_data, ignore_ins_id=item_id):
            return False
        if not utils.check_visibility(wp_pos, item, self.grid_ctx):
            return False
        return True

    @staticmethod
    def _longest_valid_segment(waypoints, valid_flags):
        # 取最长的连续有效航点段 (保持环视顺序)
        best_start, best_len = 0, 0
        cur_start, cur_len = 0, 0
        for i, ok in enumerate(valid_flags):
            if ok:
                if cur_len == 0:
                    cur_start = i
                cur_len += 1
                if cur_len > best_len:
                    best_len = cur_len
                    best_start = cur_start
            else:
                cur_len = 0
        return waypoints[best_start : best_start + best_len]

    def render_floor_plan(self, targets_path, base_pickle_path, final_pickle_path, image_path, scene_name):
        with open(base_pickle_path, "rb") as file:
            fig = pickle.load(file)

        ax = fig.axes[0]

        # 环视弧参考线 (连接各航点的虚线)
        if len(targets_path) > 1:
            wp_x = [node["pos"][0] for node in targets_path if node["id"] != 0]
            wp_y = [node["pos"][1] for node in targets_path if node["id"] != 0]
            if wp_x:
                ax.plot(
                    wp_x,
                    wp_y,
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
        item_label = targets_path[1]["item"]["label"]
        item_id = targets_path[1]["item"]["ins_id"]
        prompts = ["Group " + str(group_id)]
        prompts.append(f"Orbit around {item_label} #{item_id}")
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
    # 2. 生成任务组数据
    #

    generator = OrbitTarget(cleaned_labels_data, grid_ctx)

    valid_groups_num = 0
    failed_count = 0
    task_contents = []
    prompts_content = []

    pbar = None
    total_attempts = None
    error_msg = ""

    while valid_groups_num < groups_num:
        if total_attempts is not None and failed_count >= total_attempts:
            error_msg = f"× 错误: 所有物体经 {total_attempts} 次尝试均无法生成有效环绕路径！\n"
            break

        targets_path = generator.generate_targets_path()

        if pbar is None:
            all_items_count = sum(len(items) for items in cleaned_labels_data.values())
            if all_items_count == 0:
                error_msg = "× 错误: 场景中无可用的物体！\n"
                break
            total_attempts = max(all_items_count * 3, 30)
            pbar = tqdm(
                total=groups_num,
                desc="[Orbit Target]",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
            )

        if not targets_path:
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
        items_id = {node["item"]["ins_id"] for node in targets_path if node["id"] != 0}

        temp_pickle_path = utils.plot_floor_plan(cleaned_labels_data, highlighted_ids=items_id)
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
