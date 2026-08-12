#!/usr/bin/env python3

import math
import random

import utils


class PatternTarget:
    def __init__(self, labels_data, targets_num, grid_ctx):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

        # 轨迹图案类型
        self.pattern_types = ["rect", "tri", "c", "s", "z"]
        # self.pattern_types = ["rect"]
        # self.pattern_types = ["tri"]
        # self.pattern_types = ["c"]
        # self.pattern_types = ["s"]
        # self.pattern_types = ["z"]

        # 轨迹图案参数
        self.pattern_scale = 1.5  # 图案边长 (m)
        self.height_step = 0.1  # 高度层扫描步长 (m)
        self.waypoint_spacing = 0.2  # 航点间距 (m)
        self.pattern_idx = 0  # 内部轮转计数器
        self.mirror = False  # 镜像模式: 奇数轮翻转 x
        self.draw_yaw = False  # floor plan 是否绘制 yaw

    def generate_targets_path(self):
        pattern_type = self.pattern_types[self.pattern_idx % len(self.pattern_types)]

        # 1. 采样起点
        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            self.pattern_idx += 1  # 跳过当前无法放置的类型
            return None

        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)
        cx, cy = start_pos[0], start_pos[1]
        scale = self.pattern_scale
        z_levels = utils.build_height_levels(self.height_step, height_range=[1.0, 3.0], start_z=start_pos[2])
        closed = pattern_type in ("rect", "tri")

        # 2. 采样 yaw 角
        yaw_list = list(range(0, 360, 30))
        random.shuffle(yaw_list)
        for yaw_deg in yaw_list:
            yaw = math.radians(yaw_deg)

            # 生成 2D 航点
            if pattern_type == "z":
                waypoints_2d = self.pattern_z(cx, cy, scale, yaw)
            elif pattern_type == "c":
                waypoints_2d = self.pattern_c(cx, cy, scale, yaw)
            elif pattern_type == "s":
                waypoints_2d = self.pattern_s(cx, cy, scale, yaw)
            elif pattern_type == "tri":
                waypoints_2d = self.pattern_triangle(cx, cy, scale, yaw)
            else:  # rect
                waypoints_2d = self.pattern_rectangle(cx, cy, scale, yaw)

            # 镜像处理 (关于 yaw 轴对称)
            if self.mirror:
                c2 = math.cos(2 * yaw)
                s2 = math.sin(2 * yaw)
                waypoints_2d = [
                    (cx + (x - cx) * c2 + (y - cy) * s2, cy + (x - cx) * s2 - (y - cy) * c2) for x, y in waypoints_2d
                ]

            # 在 z 层中尝试构建 3D 路径
            path = None
            for wz in z_levels:
                path = utils.build_path(waypoints_2d, wz, all_bbox_ranges, self.grid_ctx, closed=closed)
                if path is not None:
                    break
            if path is None:
                continue

            for node in path:
                node["yaw"] = yaw

            # 去重
            positions = tuple((round(n["pos"][0], 2), round(n["pos"][1], 2), round(n["pos"][2], 2)) for n in path)
            seen_orders = self.grid_ctx.setdefault("seen_orders", set())
            if positions in seen_orders:
                continue
            seen_orders.add(positions)

            # 成功: 标记图案类型并推进轮转
            path[0]["pattern_type"] = pattern_type
            self.pattern_idx += 1

            # 切换镜像模式
            if self.pattern_idx % len(self.pattern_types) == 0:
                self.mirror = not self.mirror

            return path

        return None

    def generate_raw_prompts(self, group_id, targets_path):
        pattern_type = targets_path[0].get("pattern_type", "pattern")
        return "\n".join(["Group " + str(group_id), f"Pattern Type: {pattern_type}"])

    def pattern_rectangle(self, cx, cy, scale, angle):
        s = scale / 2.0
        r2 = math.sqrt(2)
        pts = [
            (-s / r2, s / r2),
            (s / r2, s / r2),
            (s / r2, -s / r2),
            (-s / r2, -s / r2),
        ]
        vertices = [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]
        return utils.interpolate_waypoints_line(vertices, self.waypoint_spacing, closed=True)

    def pattern_triangle(self, cx, cy, scale, angle):
        s3 = math.sqrt(3)
        pts = [
            (-scale * s3 / 6.0, scale / 2.0),
            (scale * s3 / 3.0, 0.0),
            (-scale * s3 / 6.0, -scale / 2.0),
        ]
        vertices = [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]
        return utils.interpolate_waypoints_line(vertices, self.waypoint_spacing, closed=True)

    def pattern_c(self, cx, cy, scale, angle):
        r = scale / 2.0
        n = 5
        vertices = []

        for i in range(n):
            theta = math.pi + math.pi * i / (n - 1)
            x_local = r * math.cos(theta)
            y_local = r * math.sin(theta)
            vertices.append(
                (
                    cx + x_local * math.cos(angle) - y_local * math.sin(angle),
                    cy + x_local * math.sin(angle) + y_local * math.cos(angle),
                )
            )
        return utils.interpolate_waypoints_curve(vertices, r, "c", self.waypoint_spacing, centers=[(cx, cy)])

    def pattern_s(self, cx, cy, scale, angle):
        r = scale / 2.0
        n = 5
        vertices = []

        for i in range(n):
            theta = math.pi + math.pi * i / (n - 1)
            x_local = -r + r * math.cos(theta)
            y_local = r * math.sin(theta)
            vertices.append(
                (
                    cx + x_local * math.cos(angle) - y_local * math.sin(angle),
                    cy + x_local * math.sin(angle) + y_local * math.cos(angle),
                )
            )

        for i in range(1, n):
            theta = math.pi - math.pi * i / (n - 1)
            x_local = r + r * math.cos(theta)
            y_local = r * math.sin(theta)
            vertices.append(
                (
                    cx + x_local * math.cos(angle) - y_local * math.sin(angle),
                    cy + x_local * math.sin(angle) + y_local * math.cos(angle),
                )
            )
        return utils.interpolate_waypoints_curve(
            vertices,
            r,
            "s",
            self.waypoint_spacing,
            centers=[
                (cx - r * math.cos(angle), cy - r * math.sin(angle)),
                (cx + r * math.cos(angle), cy + r * math.sin(angle)),
            ],
        )

    def pattern_z(self, cx, cy, scale, angle):
        s = scale / 2.0
        pts = [(-s, s), (-s, -s), (s, s), (s, -s)]
        vertices = [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]
        return utils.interpolate_waypoints_line(vertices, self.waypoint_spacing, closed=False)
