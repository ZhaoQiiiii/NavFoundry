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

# 扇区采样参数
FAN_ANGLE_DEG = 90.0
RAY_ANGULAR_STEP_DEG = 5.0
RADIAL_SAMPLES = 5
Z_VALUES = [2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6]
MAX_ORBIT_RADIUS = 3.0

# 路径约束
ORBIT_MIN_WAYPOINTS = 4
ORBIT_MAX_WAYPOINTS = 12

# DP 代价权重
W_DIST = 3.0
W_YAW = 1.0
W_HEIGHT = 2.0
IDEAL_SPACING = 2.0


class OrbitTarget:
    def __init__(self, labels_data, grid_ctx):
        self.labels_data = labels_data
        self.grid_ctx = grid_ctx

    def generate_targets_path(self):
        # 1. 采样起始位置
        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return []

        # 2. 展平 items + 过滤已使用
        all_items = []
        for label, items in self.labels_data.items():
            for item in items:
                all_items.append((label, item))

        used_ids = self.grid_ctx.setdefault("used_item_ids", set())
        unused_items = [x for x in all_items if x[1]["ins_id"] not in used_ids]
        candidates_pool = unused_items if unused_items else all_items
        candidates = candidates_pool.copy()
        random.shuffle(candidates)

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

            phi_ref = math.atan2(start_pos[1] - center_y, start_pos[0] - center_x)
            r_start = math.hypot(start_pos[0] - center_x, start_pos[1] - center_y)

            bbox_diag = math.hypot(size_x, size_y)
            r_min = bbox_diag / 2.0 + 1.0
            r_max = min(r_start, MAX_ORBIT_RADIUS)

            if r_max <= r_min:
                continue

            other_bboxes = [b for b in all_bbox_ranges if b["ins_id"] != item_id]

            left_rays = self.sample_sector_rays(
                center_x,
                center_y,
                r_min,
                r_max,
                phi_ref,
                1,
                item,
                disturb,
                other_bboxes,
            )
            right_rays = self.sample_sector_rays(
                center_x,
                center_y,
                r_min,
                r_max,
                phi_ref,
                -1,
                item,
                disturb,
                other_bboxes,
            )

            left_path = self.dp_select(left_rays, start_pos)
            right_path = self.dp_select(right_rays, start_pos)

            left_ok = len(left_path) >= ORBIT_MIN_WAYPOINTS
            right_ok = len(right_path) >= ORBIT_MIN_WAYPOINTS

            if not left_ok and not right_ok:
                continue

            if left_ok and right_ok:
                left_cost = self.path_total_cost(left_path, start_pos)
                right_cost = self.path_total_cost(right_path, start_pos)
                winner = left_path if left_cost <= right_cost else right_path
            elif left_ok:
                winner = left_path
            else:
                winner = right_path

            winner = self.postprocess_path(winner)
            if len(winner) < ORBIT_MIN_WAYPOINTS:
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

            for i, wp in enumerate(winner):
                node = {
                    "id": i + 1,
                    "pos": wp["pos"],
                    "yaw": wp["yaw"],
                    "item": {"label": label, "ins_id": item_id, "bbox": bbox},
                    "disturb": disturb,
                }
                targets_path.append(node)

            seen_orders.add(item_order)
            used_ids.add(item_id)
            return targets_path

        return []

    def render_floor_plan(self, targets_path, base_pickle_path, final_pickle_path, image_path, scene_name):
        with open(base_pickle_path, "rb") as file:
            fig = pickle.load(file)

        ax = fig.axes[0]

        if len(targets_path) > 1:
            wp_x = [node["pos"][0] for node in targets_path if node["id"] != 0]
            wp_y = [node["pos"][1] for node in targets_path if node["id"] != 0]
            if wp_x:
                ax.plot(wp_x, wp_y, color="blue", linestyle=":", alpha=0.5, linewidth=1.0, zorder=100, label="orbit")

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
                cur_pos = np.array([node["pos"][0], node["pos"][1]])
                dir_vec = np.array([np.cos(node["yaw"]), np.sin(node["yaw"])])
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

        for node in targets_path:
            if node["id"] == 0:
                continue
            cx_i, cy_i, _ = utils.get_bbox_center(node["item"]["bbox"])
            w, h, a = 0.8, 0.5, 0
            t = np.linspace(0, 2 * np.pi, 100)
            ex = cx_i + w * np.cos(t) * np.cos(a) - h * np.sin(t) * np.sin(a)
            ey = cy_i + w * np.cos(t) * np.sin(a) + h * np.sin(t) * np.cos(a)
            ax.plot(ex, ey, color="red", linestyle="--", alpha=0.7, linewidth=1.5)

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
        prompts = ["Group " + str(group_id)]
        prompts.append(f"Orbit around {item_label} #{item_id}")
        return "\n".join(prompts)

    def sample_sector_rays(self, cx, cy, r_min, r_max, phi_ref, sign, item, disturb, other_bboxes):
        """3D 扇区采样: 每条射线从远到近, 可见性失败即终止."""
        fan_rad = math.radians(FAN_ANGLE_DEG)
        step_rad = math.radians(RAY_ANGULAR_STEP_DEG)
        n_rays = int(fan_rad / step_rad)

        r_values = np.linspace(r_max, r_min, RADIAL_SAMPLES)
        z_values = Z_VALUES
        grid_ctx = self.grid_ctx

        rays = []
        for i in range(1, n_rays + 1):
            theta = phi_ref + sign * step_rad * i

            ray_candidates = []
            for r in r_values:
                found_at_this_r = False
                for z in z_values:
                    wx = cx + r * math.cos(theta)
                    wy = cy + r * math.sin(theta)
                    wp_pos = [wx, wy, z]
                    wp_yaw = math.atan2(cy - wy, cx - wx)

                    wp = {"pos": wp_pos, "yaw": wp_yaw, "theta": theta, "r": r, "z": z}

                    if not utils.is_point_safe(wp_pos, other_bboxes, grid_ctx):
                        continue
                    if not utils.check_ground_below(wp_pos, grid_ctx):
                        continue
                    if not utils.is_disturb_zone_safe(wp_pos, disturb, other_bboxes, grid_ctx):
                        continue
                    if not utils.check_visibility(wp_pos, item, grid_ctx):
                        found_at_this_r = None
                        break

                    found_at_this_r = True
                    ray_candidates.append(wp)

                if found_at_this_r is None:
                    break

            if ray_candidates:
                rays.append(ray_candidates)

        return rays

    @staticmethod
    def dp_select(rays, start_pos):
        if not rays:
            return []

        N = len(rays)
        dp = [None] * N

        dp[0] = []
        for wp in rays[0]:
            cost = OrbitTarget.transition_cost_from_point(start_pos, wp)
            dp[0].append((cost, None))

        for i in range(1, N):
            dp[i] = []
            for k, wp_k in enumerate(rays[i]):
                best_cost = float("inf")
                best_prev = None
                for j, wp_j in enumerate(rays[i - 1]):
                    if wp_k["r"] > wp_j["r"]:
                        continue
                    trans = OrbitTarget.transition_cost(wp_j, wp_k)
                    total = dp[i - 1][j][0] + trans
                    if total < best_cost:
                        best_cost = total
                        best_prev = j
                dp[i].append((best_cost, best_prev))

        best_idx = min(range(len(dp[-1])), key=lambda j: dp[-1][j][0])

        path = []
        cur_layer = N - 1
        cur_idx = best_idx
        while cur_layer >= 0:
            path.append(rays[cur_layer][cur_idx])
            prev_idx = dp[cur_layer][cur_idx][1]
            if prev_idx is None:
                break
            cur_layer -= 1
            cur_idx = prev_idx

        path.reverse()
        return path

    @staticmethod
    def transition_cost(src, dst):
        p1 = np.array(src["pos"])
        p2 = np.array(dst["pos"])

        dist = float(np.linalg.norm(p2 - p1))
        dist_cost = abs(dist - IDEAL_SPACING) * W_DIST

        yaw_diff = abs(src["yaw"] - dst["yaw"])
        yaw_diff = min(yaw_diff, 2 * math.pi - yaw_diff)
        yaw_cost = yaw_diff * W_YAW

        height_cost = abs(p2[2] - p1[2]) * W_HEIGHT

        return dist_cost + yaw_cost + height_cost

    @staticmethod
    def transition_cost_from_point(start_pos, dst):
        p1 = np.array(start_pos)
        p2 = np.array(dst["pos"])

        dist = float(np.linalg.norm(p2 - p1))
        dist_cost = abs(dist - IDEAL_SPACING) * W_DIST

        height_cost = abs(p2[2] - p1[2]) * W_HEIGHT

        return dist_cost + height_cost

    @staticmethod
    def path_total_cost(path, start_pos):
        if not path:
            return float("inf")
        cost = OrbitTarget.transition_cost_from_point(start_pos, path[0])
        for i in range(1, len(path)):
            cost += OrbitTarget.transition_cost(path[i - 1], path[i])
        return cost

    @staticmethod
    def postprocess_path(path):
        if not path:
            return path

        n = len(path)
        if n > ORBIT_MAX_WAYPOINTS:
            step = (n - 1) / (ORBIT_MAX_WAYPOINTS - 1)
            indices = sorted(set(int(round(i * step)) for i in range(ORBIT_MAX_WAYPOINTS)))
            path = [path[i] for i in indices]

        if len(path) <= 1:
            return path

        merged = [path[0]]
        for wp in path[1:]:
            prev = merged[-1]
            dx = wp["pos"][0] - prev["pos"][0]
            dy = wp["pos"][1] - prev["pos"][1]
            dz = wp["pos"][2] - prev["pos"][2]
            if math.hypot(dx, dy, dz) < 1.0:
                mid_pos = [
                    (prev["pos"][0] + wp["pos"][0]) / 2,
                    (prev["pos"][1] + wp["pos"][1]) / 2,
                    (prev["pos"][2] + wp["pos"][2]) / 2,
                ]
                merged[-1] = {"pos": mid_pos, "yaw": wp["yaw"], "theta": wp["theta"], "r": wp["r"]}
            else:
                merged.append(wp)

        return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups-num", type=int, required=True)
    parser.add_argument("--scene-path", required=True)
    parser.add_argument("--tasks-path", required=True)
    parser.add_argument("--start-id", type=int, required=True)
    args = parser.parse_args()

    groups_num = args.groups_num
    scene_path = args.scene_path
    tasks_path = args.tasks_path
    start_id = args.start_id

    # 1. 读取数据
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

    # 2. 生成任务组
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
                desc="[Orbit Target]",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
            )

        if not targets_path:
            failed_count += 1
            pbar.set_postfix({
                    "失败次数": f"{failed_count}/{total_attempts}",
                    "起点轮次": f"{grid_ctx.get('start_pool_round', 1)}/{utils.DEFAULT_START_POOL_ROUNDS}",
                })
            continue

        valid_groups_num += 1
        pbar.update(1)
        pbar.set_postfix({
                    "失败次数": f"{failed_count}/{total_attempts}",
                    "起点轮次": f"{grid_ctx.get('start_pool_round', 1)}/{utils.DEFAULT_START_POOL_ROUNDS}",
                })

        task_contents.append(utils.targets_path_to_txt(targets_path, start_id))

        image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")
        items_id = {node["item"]["ins_id"] for node in targets_path if node["id"] != 0}

        temp_pickle_path = utils.plot_floor_plan(cleaned_labels_data, highlighted_ids=items_id)
        generator.render_floor_plan(targets_path, temp_pickle_path, pickle_path, image_path, scene_name)
        os.unlink(temp_pickle_path)

        prompts_content.append(generator.generate_raw_prompts(start_id, targets_path))
        start_id += 1

    if pbar is not None:
        pbar.close()
    if error_msg:
        print(error_msg)

    # 3. 写入数据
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
