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

# 环绕参数
N_WAYPOINTS = 12  # 圆周上均匀航点数 (30° 间隔)
RADIUS_STEP = 0.3  # 同心圆半径递减步长 (m)
HEIGHT_DELTAS = [0.0, 0.05, -0.05, 0.1, -0.1]  # 高度偏移量, 中心优先交替上下
MAX_ORBIT_RADIUS = 3.0  # 最大环绕半径 (m)
ORBIT_MIN_WAYPOINTS = 4  # 最少航点数 (4 × 30° = 90° 覆盖)


class OrbitTarget:
    def __init__(self, labels_data, grid_ctx):
        self.labels_data = labels_data
        self.grid_ctx = grid_ctx

    def generate_targets_path(self):
        # 1. 采样起始位置
        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return [], None

        # 2. 展平 items + 过滤已使用
        all_items = []
        for label, items in self.labels_data.items():
            for item in items:
                all_items.append((label, item))

        used_ids = self.grid_ctx.setdefault("used_item_ids", set())
        unused_items = [x for x in all_items if x[1]["ins_id"] not in used_ids]
        candidates_pool = unused_items if unused_items else all_items
        candidates = candidates_pool.copy()

        # 低频优先排序: item 被成功选入路径的次数越少, 排在越前面
        usage_count = self.grid_ctx.setdefault("item_usage_count", {})

        def usage_key(x):
            cnt = usage_count.get(x[1]["ins_id"], 0)
            return cnt + random.random() * 0.5

        candidates.sort(key=usage_key)

        # 3. 预提取 bbox
        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)

        # 4. 遍历候选物体
        for label, item in candidates:
            item_id = item["ins_id"]
            bbox = item["bbox"]
            center_x, center_y, center_z = utils.get_bbox_center(bbox)
            x_coords, y_coords, _ = utils.get_bbox_coords(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            disturb = utils.calc_disturb(item)

            r_start = math.hypot(start_pos[0] - center_x, start_pos[1] - center_y)
            if r_start > MAX_ORBIT_RADIUS + 0.5:
                continue

            bbox_diag = math.hypot(size_x, size_y)
            r_min = bbox_diag / 2.0 + 0.5
            r_max = min(r_start, MAX_ORBIT_RADIUS)

            if r_max <= r_min:
                continue

            other_bboxes = [b for b in all_bbox_ranges if b["ins_id"] != item_id]

            # 生成环视目标点序列
            winner, _, _ = self.scan_orbit_layers(
                center_x, center_y, center_z, r_min, r_max, item, other_bboxes, start_pos
            )
            if winner is None:
                continue

            # 去重检查
            item_order = tuple(item_id for _ in winner)
            item_set = frozenset([item_id])

            seen_orders = self.grid_ctx.setdefault("seen_orders", set())
            if item_order in seen_orders:
                continue

            used_item_sets = self.grid_ctx.setdefault("used_item_sets", set())
            if item_set in used_item_sets:
                strict_failures = self.grid_ctx.get("strict_failures", 0)
                pool_sz = len(self.grid_ctx.get("start_pool", []))
                strict_limit = max(pool_sz // 2, 3) if pool_sz > 0 else 3
                if strict_failures < strict_limit:
                    self.grid_ctx["strict_failures"] = strict_failures + 1
                    continue
            else:
                used_item_sets.add(item_set)
                self.grid_ctx["strict_failures"] = 0

            # 构造输出
            start_node = {"id": 0, "pos": start_pos, "item": None}
            targets_path = [start_node]
            for i, (_, wp_pos, wp_yaw) in enumerate(winner):
                node = {
                    "id": i + 1,
                    "pos": wp_pos,
                    "yaw": wp_yaw,
                    "item": {"label": label, "ins_id": item_id, "bbox": bbox},
                    "disturb": disturb,
                }
                targets_path.append(node)

            seen_orders.add(item_order)
            used_ids.add(item_id)

            # 累加使用频率
            usage_count = self.grid_ctx.setdefault("item_usage_count", {})
            usage_count[item_id] = usage_count.get(item_id, 0) + 1
            # 同 label 下的其他 items 也降频
            for other in self.labels_data.get(label, []):
                oid = other["ins_id"]
                if oid != item_id:
                    usage_count[oid] = usage_count.get(oid, 0) + 1

            return targets_path, (center_x, center_y, center_z)

        return [], None

    def render_floor_plan(self, targets_path, base_pickle_path, final_pickle_path, image_path, scene_name):
        with open(base_pickle_path, "rb") as file:
            fig = pickle.load(file)

        ax = fig.axes[0]

        for i, node in enumerate(targets_path):
            color = "red" if node["id"] == 0 else "green"
            lbl = "start" if node["id"] == 0 else "target"
            ms = 8 if node["id"] == 0 else 6
            ax.plot(
                node["pos"][0],
                node["pos"][1],
                marker="o",
                color=color,
                markersize=ms,
                linestyle="none",
                zorder=500,
                label=lbl,
            )
            if i > 0:
                cur = np.array([node["pos"][0], node["pos"][1]])
                d = np.array([np.cos(node["yaw"]), np.sin(node["yaw"])])
                ax.add_patch(
                    FancyArrowPatch(
                        cur,
                        cur + d * 0.5,
                        arrowstyle="->",
                        color="green",
                        linewidth=1.5,
                        linestyle="--",
                        mutation_scale=12,
                        zorder=500,
                    )
                )

        for i in range(len(targets_path) - 1):
            ax.add_patch(
                FancyArrowPatch(
                    targets_path[i]["pos"],
                    targets_path[i + 1]["pos"],
                    arrowstyle="->",
                    color="orange",
                    linewidth=1.5,
                    mutation_scale=12,
                    zorder=500,
                )
            )

        for node in targets_path:
            if node["id"] == 0:
                continue
            cx_i, cy_i, _ = utils.get_bbox_center(node["item"]["bbox"])
            t = np.linspace(0, 2 * np.pi, 100)
            ax.plot(
                cx_i + 0.8 * np.cos(t), cy_i + 0.5 * np.sin(t), color="red", linestyle="--", alpha=0.7, linewidth=1.5
            )

        ax.set_title(scene_name)
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0)
        plt.savefig(image_path, dpi=300, bbox_inches="tight")
        with open(final_pickle_path, "wb") as file:
            pickle.dump(fig, file)
        plt.close(fig)

    def generate_raw_prompts(self, group_id, targets_path):
        item_label = targets_path[1]["item"]["label"]
        item_id = targets_path[1]["item"]["ins_id"]
        return "\n".join(["Group " + str(group_id), f"Orbit around {item_label} #{item_id}"])

    def scan_orbit_layers(self, cx, cy, cz, r_min, r_max, item, other_bboxes, start_pos):
        # 生成环视目标点

        r = r_max
        while r >= r_min - 1e-9:
            for dh in HEIGHT_DELTAS:
                h = cz + dh
                all_wps = self.generate_circle_waypoints(cx, cy, h, r, N_WAYPOINTS)
                n = len(all_wps)

                # 检查目标点可行性 (弱检查)
                safe = [
                    not utils.is_inside_any_bbox(wp[1], other_bboxes)
                    and utils.check_ground_below(wp[1], self.grid_ctx)
                    and utils.check_visibility(wp[1], item, self.grid_ctx)
                    for wp in all_wps
                ]

                best_i = min(
                    range(n),
                    key=lambda i: (start_pos[0] - all_wps[i][1][0]) ** 2 + (start_pos[1] - all_wps[i][1][1]) ** 2,
                )

                ccw_count = 0
                for offset in range(n):
                    if safe[(best_i + offset) % n]:
                        ccw_count += 1
                    else:
                        break

                cw_count = 0
                for offset in range(n):
                    if safe[(best_i - offset + n) % n]:
                        cw_count += 1
                    else:
                        break

                max_count = max(ccw_count, cw_count)
                if max_count >= ORBIT_MIN_WAYPOINTS:
                    if ccw_count >= cw_count:
                        winner = [all_wps[(best_i + i) % n] for i in range(ccw_count)]
                    else:
                        winner = [all_wps[(best_i - i + n) % n] for i in range(cw_count)]
                    return winner, r, h

            r = round(r - RADIUS_STEP, 10)
        return None, None, None

    @staticmethod
    def generate_circle_waypoints(cx, cy, cz, radius, n):
        waypoints = []
        for i in range(n):
            theta = 2.0 * math.pi * i / n
            wx = cx + radius * math.cos(theta)
            wy = cy + radius * math.sin(theta)
            yaw = math.atan2(cy - wy, cx - wx)
            waypoints.append((theta, [wx, wy, cz], yaw))
        return waypoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups-num", type=int, required=True)
    parser.add_argument("--scene-path", required=True)
    parser.add_argument("--tasks-path", required=True)
    parser.add_argument("--start-id", type=int, required=True)
    args = parser.parse_args()

    groups_num, scene_path, tasks_path, start_id = args.groups_num, args.scene_path, args.tasks_path, args.start_id
    scene_name = os.path.basename(os.path.normpath(scene_path))
    labels_file = os.path.join(scene_path, "labels.json")

    if os.path.exists(tasks_path):
        shutil.rmtree(tasks_path)
    os.makedirs(tasks_path)

    if not os.path.exists(labels_file):
        print(f"错误: labels.json 不存在: {labels_file}")
        sys.exit(1)

    grid_ctx = utils.load_occ_grid(scene_path)
    labels_data = utils.read_labels_data(labels_file)
    raw_labels, viz_labels = utils.clean_labels_data(labels_data)

    generator = OrbitTarget(raw_labels, grid_ctx)

    valid_groups_num = 0
    failed_count = 0
    task_contents = []
    prompts_content = []
    pbar = None
    total_attempts = None
    error_msg = ""

    while valid_groups_num < groups_num:
        if total_attempts is not None and failed_count >= total_attempts:
            error_msg = (
                f"错误: 起点候选池 {len(grid_ctx['start_pool'])} 个起点经 "
                f"{utils.DEFAULT_START_POOL_ROUNDS} 轮循环均已尝试, 无法生成更多任务组！\n"
            )
            break

        targets_path, center = generator.generate_targets_path()

        if pbar is None:
            pool_size = len(grid_ctx.get("start_pool", []))
            if pool_size == 0:
                error_msg = "错误: 起点候选池为空, 无法生成任务！\n"
                break
            total_attempts = pool_size * utils.DEFAULT_START_POOL_ROUNDS
            pbar = tqdm(
                total=groups_num,
                desc="[Orbit Target]",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
            )

        if not targets_path:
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

        task_contents.append(utils.targets_path_to_txt(targets_path, start_id, center=center))

        items_id = {node["item"]["ins_id"] for node in targets_path if node["id"] != 0}

        image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")

        merged_viz = utils.merge_labels(viz_labels, raw_labels, items_id)
        temp_pickle_path = utils.plot_floor_plan(merged_viz, highlighted_ids=items_id)
        generator.render_floor_plan(targets_path, temp_pickle_path, pickle_path, image_path, scene_name)
        os.unlink(temp_pickle_path)

        prompts_content.append(generator.generate_raw_prompts(start_id, targets_path))
        start_id += 1

    if pbar is not None:
        pbar.close()
    if error_msg:
        print(error_msg)

    with open(os.path.join(tasks_path, "all_tasks.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(task_contents) + "\n")
    with open(os.path.join(tasks_path, "prompts.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(prompts_content) + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
