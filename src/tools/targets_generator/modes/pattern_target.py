#!/usr/bin/env python3

import math
import random

import utils


class PatternTarget:

    PATTERN_TYPES = ["rect", "tri", "z", "s", "c"]
    # PATTERN_TYPES = ["tri", "z", "s", "c"]
    # PATTERN_TYPES = ["z", "s", "c"]
    # PATTERN_TYPES = ["s", "c"]
    # PATTERN_TYPES = ["c"]

    def __init__(self, labels_data, targets_num, grid_ctx, pattern_types=None):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

        # 轨迹图案参数
        self.pattern_types = pattern_types if pattern_types else self.PATTERN_TYPES
        self.pattern_scale = 1.5  # 图案边长 (m)
        self.height_step = 0.05  # 高度层扫描步长 (m)
        self.waypoint_spacing = 0.2  # 航点间距 (m)
        self.draw_yaw = False  # floor plan 不绘制 yaw 箭头
        self.pattern_idx = 0  # 内部轮转计数器

    def generate_targets_path(self):
        # 轮转选取图案类型
        pattern_type = self.pattern_types[self.pattern_idx % len(self.pattern_types)]

        # 1. 采样起点
        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return None

        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)
        cx, cy = start_pos[0], start_pos[1]
        angle = random.uniform(0.0, math.pi)
        z_levels = utils.build_height_levels(self.height_step)

        # 2. 生成 2D 图案顶点
        scale = self.pattern_scale
        if pattern_type == "z":
            vertices_2d = self.pattern_z(cx, cy, scale, angle)
        elif pattern_type == "c":
            vertices_2d = self.pattern_c(cx, cy, scale, angle)
        elif pattern_type == "s":
            vertices_2d = self.pattern_s(cx, cy, scale, angle)
        elif pattern_type == "tri":
            vertices_2d = self.pattern_triangle(cx, cy, scale, angle)
        else:  # rect
            vertices_2d = self.pattern_rectangle(cx, cy, scale, angle)

        closed = pattern_type in ("rect", "tri")
        waypoints_2d = utils.interpolate_waypoints(vertices_2d, self.waypoint_spacing, closed=closed)

        # 3. 在 z 层中尝试构建 3D 路径
        path = None
        for wz in z_levels:
            path = utils.build_path(waypoints_2d, wz, all_bbox_ranges, self.grid_ctx, closed=closed)
            if path is not None:
                break
        if path is None:
            return None

        # 3.5. 统一 yaw = angle (FIX_YAW 模式, 机体坐标系"前"=angle)
        for node in path:
            node["yaw"] = angle

        # 4. 去重
        positions = tuple((round(n["pos"][0], 2), round(n["pos"][1], 2), round(n["pos"][2], 2)) for n in path)
        seen_orders = self.grid_ctx.setdefault("seen_orders", set())
        if positions in seen_orders:
            return None
        seen_orders.add(positions)

        # 5. 标记图案类型并推进轮转
        path[0]["pattern_type"] = pattern_type
        self.pattern_idx += 1

        return path

    def generate_raw_prompts(self, group_id, targets_path):
        pattern_type = targets_path[0].get("pattern_type", "pattern")
        return "\n".join(["Group " + str(group_id), f"Pattern: {pattern_type} ({len(targets_path) - 1} waypoints)"])

    @staticmethod
    def pattern_rectangle(cx, cy, scale, angle):
        s = scale / 2.0
        r2 = math.sqrt(2)
        pts = [
            (-s / r2, s / r2),
            (s / r2, s / r2),
            (s / r2, -s / r2),
            (-s / r2, -s / r2),
        ]
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]

    @staticmethod
    def pattern_triangle(cx, cy, scale, angle):
        s3 = math.sqrt(3)
        pts = [
            (-scale * s3 / 6.0, scale / 2.0),
            (scale * s3 / 3.0, 0.0),
            (-scale * s3 / 6.0, -scale / 2.0),
        ]
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]

    @staticmethod
    def pattern_z(cx, cy, scale, angle):
        s = scale / 2.0
        pts = [(-s, s), (s, s), (-s, -s), (s, -s)]
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]

    @staticmethod
    def pattern_s(cx, cy, scale, angle):
        r = scale / 4.0
        n = 5
        pts = []

        for i in range(n):
            theta = math.pi / 2 + math.pi * i / (n - 1)
            pts.append((-r * math.cos(theta), r + r * math.sin(theta)))

        for i in range(1, n):
            theta = math.pi / 2 - math.pi * i / (n - 1)
            pts.append((-r * math.cos(theta), -r + r * math.sin(theta)))
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]

    @staticmethod
    def pattern_c(cx, cy, scale, angle):
        r = scale / 2.0
        n = 8
        pts = []

        for i in range(n):
            theta = math.pi / 2 - math.pi * i / (n - 1)
            pts.append((r * math.cos(theta), r * math.sin(theta)))
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]
