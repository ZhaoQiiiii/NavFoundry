#!/usr/bin/env python3

import math

import utils


class PatternTarget:
    def __init__(self, labels_data, targets_num, grid_ctx):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

        # 轨迹图案类型
        self.pattern_types = ["rect", "tri", "c", "s", "z"]
        # self.pattern_types = ["c", "s", "z"]
        # self.pattern_types = ["s", "z"]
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

        # 2. 遍历多个角度
        for angle_deg in range(0, 360, 30):
            angle = math.radians(angle_deg)

            # 生成 2D 图案顶点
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

            # 镜像模式: 相对中心垂直翻转 (Y 轴对称)
            if self.mirror:
                vertices_2d = [(x, 2 * cy - y) for x, y in vertices_2d]

            waypoints_2d = utils.interpolate_waypoints(vertices_2d, self.waypoint_spacing, closed=closed)

            # 在 z 层中尝试构建 3D 路径
            path = None
            for wz in z_levels:
                path = utils.build_path(waypoints_2d, wz, all_bbox_ranges, self.grid_ctx, closed=closed)
                if path is not None:
                    break
            if path is None:
                continue

            for node in path:
                node["yaw"] = angle

            # 去重
            positions = tuple((round(n["pos"][0], 2), round(n["pos"][1], 2), round(n["pos"][2], 2)) for n in path)
            seen_orders = self.grid_ctx.setdefault("seen_orders", set())
            if positions in seen_orders:
                continue
            seen_orders.add(positions)

            # 成功: 标记图案类型并推进轮转
            path[0]["pattern_type"] = pattern_type
            self.pattern_idx += 1

            # 镜像模式
            if self.pattern_idx % len(self.pattern_types) == 0:
                self.mirror = not self.mirror

            return path

        return None

    def generate_raw_prompts(self, group_id, targets_path):
        pattern_type = targets_path[0].get("pattern_type", "pattern")
        return "\n".join(["Group " + str(group_id), f"Pattern Type: {pattern_type}"])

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
    def pattern_c(cx, cy, scale, angle):
        r = scale / 2.0
        n = 8
        pts = []
        for i in range(n):
            theta = math.pi / 2 - math.pi * i / (n - 1)
            pts.append((r * math.cos(theta), r * math.sin(theta)))
        return [
            (
                cx - y * math.cos(angle) - x * math.sin(angle),
                cy - y * math.sin(angle) + x * math.cos(angle),
            )
            for x, y in pts
        ]

    @staticmethod
    def pattern_s(cx, cy, scale, angle):
        r = scale / 2.0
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
                cx - y * math.cos(angle) - x * math.sin(angle),
                cy - y * math.sin(angle) + x * math.cos(angle),
            )
            for x, y in pts
        ]

    @staticmethod
    def pattern_z(cx, cy, scale, angle):
        s = scale / 2.0
        pts = [(-s, s), (-s, -s), (s, s), (s, -s)]
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]
