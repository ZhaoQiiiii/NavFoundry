#!/usr/bin/env python3

import math
import pickle
import random

import matplotlib.pyplot as plt
import numpy as np
import utils
from matplotlib.patches import FancyArrowPatch


class PatternTarget:
    def __init__(self, labels_data, targets_num, grid_ctx):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

        # 轨迹图案参数
        self.pattern_types = ["z", "c", "s", "rectangle", "triangle"]
        self.pattern_scale = 3.0       # 图案边长 (m)
        self.pattern_height = 1.5      # 飞行高度 (m)

    def generate_targets_path(self):

        #
        # 1. 生成初始位置
        #

        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return []

        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)

        #
        # 2. 随机选图案 + 生成 2D 航点
        #

        pattern_type = random.choice(self.pattern_types)
        scale = self.pattern_scale
        wz = self.pattern_height

        waypoints_2d = self.generate_pattern_2d(start_pos[0], start_pos[1], scale, pattern_type)

        #
        # 3. 安全检查 + 构造路径节点
        #

        start_node = {"id": 0, "pos": start_pos, "item": None}
        targets_path = [start_node]

        prev_pos = start_pos
        for wx, wy in waypoints_2d:
            cur_pos = [wx, wy, wz]

            # Check 1: 位置安全检查
            if not utils.is_point_safe(cur_pos, all_bbox_ranges, self.grid_ctx):
                continue

            # Check 2: 地面支撑检查
            if not utils.check_ground_below(cur_pos, self.grid_ctx):
                continue

            cur_yaw = self.calculate_target_yaw(prev_pos, cur_pos)

            node = {
                "id": len(targets_path),
                "pos": cur_pos,
                "yaw": cur_yaw,
                "disturb": [0.20, 0.20, 0.0],
            }
            targets_path.append(node)
            prev_pos = cur_pos

        if len(targets_path) < 3:  # start + 至少 2 个航点
            return []

        #
        # 4. 路径去重 (基于位置哈希)
        #

        path_points = [n["pos"] for n in targets_path[1:]]
        pos_key = tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in path_points)

        seen_orders = self.grid_ctx.setdefault("seen_orders", set())
        if pos_key in seen_orders:
            return []
        seen_orders.add(pos_key)

        return targets_path

    def generate_pattern_2d(self, cx, cy, scale, pattern_type):
        # 生成 2D 图案航点序列

        if pattern_type == "z":
            return self.pattern_z(cx, cy, scale)
        elif pattern_type == "c":
            return self.pattern_c(cx, cy, scale)
        elif pattern_type == "s":
            return self.pattern_s(cx, cy, scale)
        elif pattern_type == "rectangle":
            return self.pattern_rectangle(cx, cy, scale)
        elif pattern_type == "triangle":
            return self.pattern_triangle(cx, cy, scale)
        return []

    # ---- Z 形 ----
    @staticmethod
    def pattern_z(cx, cy, scale):
        s = scale / 2.0
        return [
            (cx - s, cy + s),   # 左上
            (cx + s, cy + s),   # 右上
            (cx - s, cy - s),   # 左下
            (cx + s, cy - s),   # 右下
        ]

    # ---- C 形 ----
    @staticmethod
    def pattern_c(cx, cy, scale):
        r = scale / 2.0
        n = 8
        pts = []
        for i in range(n):
            theta = math.pi * 1.5 - math.pi * i / (n - 1)  # 270° → 90°
            pts.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
        return pts

    # ---- S 形 ----
    @staticmethod
    def pattern_s(cx, cy, scale):
        r = scale / 4.0
        n = 10
        pts = []
        for i in range(n):
            t = i / (n - 1)                      # 0 → 1
            theta = math.pi * 1.5 - t * 2 * math.pi  # 270° → -90°
            offset_x = (2 * t - 1) * r
            pts.append((cx + offset_x + r * math.cos(theta), cy + r * math.sin(theta)))
        return pts

    # ---- 矩形 ----
    @staticmethod
    def pattern_rectangle(cx, cy, scale):
        s = scale / 2.0
        return [
            (cx - s, cy + s),   # 左上
            (cx + s, cy + s),   # 右上
            (cx + s, cy - s),   # 右下
            (cx - s, cy - s),   # 左下
        ]

    # ---- 三角形 ----
    @staticmethod
    def pattern_triangle(cx, cy, scale):
        s = scale / 2.0
        return [
            (cx, cy + s),                         # 顶点
            (cx - s * math.cos(math.pi / 6), cy - s * math.sin(math.pi / 6)),
            (cx + s * math.cos(math.pi / 6), cy - s * math.sin(math.pi / 6)),
        ]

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
            if "yaw" in node:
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

        # Plot Configuration
        ax.set_title(scene_name)
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0)
        plt.savefig(image_path, dpi=300, bbox_inches="tight")
        with open(final_pickle_path, "wb") as file:
            pickle.dump(fig, file)
        plt.close(fig)

    def generate_raw_prompts(self, group_id, targets_path):
        prompts = ["Group " + str(group_id)]
        prompts.append(f"Pattern flight ({len(targets_path) - 1} waypoints)")
        return "\n".join(prompts)

    @staticmethod
    def calculate_target_yaw(p1, p2):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return math.atan2(dy, dx)
