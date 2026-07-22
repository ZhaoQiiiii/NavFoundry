#!/usr/bin/env python3

import math
import pickle
import random

import matplotlib.pyplot as plt
import numpy as np
import utils
from matplotlib.patches import FancyArrowPatch

# 环绕参数
N_WAYPOINTS = 12  # 圆周上均匀航点数 (30° 间隔)
RADIUS_STEP = 0.3  # 同心圆半径递减步长 (m)
HEIGHT_DELTAS = [0.0, 0.05, -0.05, 0.1, -0.1]  # 高度偏移量, 中心优先交替上下
MAX_ORBIT_RADIUS = 3.0  # 最大环绕半径 (m)
ORBIT_MIN_WAYPOINTS = 4  # 最少航点数 (4 × 30° = 90° 覆盖)


class OrbitTarget:
    def __init__(self, labels_data, _, grid_ctx, neighbor_check=1):
        self.labels_data = labels_data
        self.grid_ctx = grid_ctx
        self.neighbor_check = neighbor_check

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
                    and utils.check_visibility(wp[1], item, self.grid_ctx, neighbor_check=self.neighbor_check)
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
