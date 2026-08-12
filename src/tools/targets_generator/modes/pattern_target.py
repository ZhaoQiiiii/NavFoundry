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
        self.waypoint_spacing = 0.2  # 航点间距 (m)
        self.pattern_idx = 0  # 内部轮转计数器
        self.mirror = False  # 镜像模式: 奇数轮翻转 x
        self.draw_yaw = False  # floor plan 是否绘制 yaw

        # 采样参数 (start, step, count)
        self.yaw_cfg = (0, 30, 12)  # 轨迹角度
        self.scale_cfg = (1.5, 0.2, 16)  # 轨迹尺度
        self.height_cfg = (1.0, 0.1, 21)  # 轨迹高度

    def generate_targets_path(self):
        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)
        pattern_type = self.pattern_types[self.pattern_idx % len(self.pattern_types)]
        closed = pattern_type in ("rect", "tri")

        # 1. 采样起点
        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return None
        init_x, init_y = start_pos[0], start_pos[1]

        # 2. 采样 yaw + scale + height 列表
        yaw_start, yaw_step, yaw_n = self.yaw_cfg
        scl_start, scl_step, scl_n = self.scale_cfg
        hgt_start, hgt_step, hgt_n = self.height_cfg

        yaw_list = [yaw_start + yaw_step * i for i in range(yaw_n)]
        scale_list = [scl_start + scl_step * i for i in range(scl_n)]
        height_list = [hgt_start + hgt_step * i for i in range(hgt_n)]

        # 3. 起点预过滤
        min_r = scl_start / 2.0
        quick_check = [(min_r, 0), (-min_r, 0), (0, min_r), (0, -min_r)]
        if any(
            not utils.is_point_safe([init_x + dx, init_y + dy, start_pos[2]], all_bbox_ranges, self.grid_ctx)
            for dx, dy in quick_check
        ):
            return None

        # 4. 生成特殊轨迹形状
        random.shuffle(yaw_list)
        for yaw_deg in yaw_list:
            yaw = math.radians(yaw_deg)
            random.shuffle(scale_list)

            for scale in scale_list:
                # 参数级去重: 跳过已成功的 (pattern, yaw, scale) 组合
                yaw_key = round((yaw_deg - yaw_start) / yaw_step)
                scale_key = round((scale - scl_start) / scl_step)
                param_key = (pattern_type, yaw_key, scale_key)
                used_params = self.grid_ctx.setdefault("used_params", set())
                if param_key in used_params:
                    continue

                # 生成 2D 航点 + 几何中心 (内部反算 cx,cy)
                if pattern_type == "z":
                    waypoints_2d, cx, cy = self.pattern_z(init_x, init_y, scale, yaw)
                elif pattern_type == "c":
                    waypoints_2d, cx, cy = self.pattern_c(init_x, init_y, scale, yaw)
                elif pattern_type == "s":
                    waypoints_2d, cx, cy = self.pattern_s(init_x, init_y, scale, yaw)
                elif pattern_type == "tri":
                    waypoints_2d, cx, cy = self.pattern_triangle(init_x, init_y, scale, yaw)
                else:  # rect
                    waypoints_2d, cx, cy = self.pattern_rectangle(init_x, init_y, scale, yaw)

                # 镜像处理 (关于 yaw 轴对称)
                if self.mirror:
                    c2 = math.cos(2 * yaw)
                    s2 = math.sin(2 * yaw)
                    waypoints_2d = [
                        (cx + (x - cx) * c2 + (y - cy) * s2, cy + (x - cx) * s2 - (y - cy) * c2)
                        for x, y in waypoints_2d
                    ]

                # 在 z 层中尝试构建 3D 路径
                random.shuffle(height_list)
                path = None
                for wz in height_list:
                    path = utils.build_continuous_path(waypoints_2d, wz, all_bbox_ranges, self.grid_ctx, closed=closed)
                    if path is not None:
                        break
                if path is None:
                    continue

                for node in path:
                    node["yaw"] = yaw

                # 成功: 记录参数 + 推进轮转
                used_params.add(param_key)
                path[0]["pattern_type"] = pattern_type
                self.pattern_idx += 1
                if self.pattern_idx % len(self.pattern_types) == 0:
                    self.mirror = not self.mirror
                return path

        return None

    def generate_raw_prompts(self, group_id, targets_path):
        pattern_type = targets_path[0].get("pattern_type", "pattern")
        return "\n".join(["Group " + str(group_id), f"Pattern Type: {pattern_type}"])

    def pattern_rectangle(self, init_x, init_y, scale, angle):
        h = scale / (2.0 * math.sqrt(2))
        c, s = math.cos(angle), math.sin(angle)
        cx = init_x + h * (c + s)
        cy = init_y + h * (s - c)
        pts = [
            (-h, h),
            (h, h),
            (h, -h),
            (-h, -h),
        ]
        vertices = [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]
        return utils.interpolate_waypoints_line(vertices, self.waypoint_spacing, closed=True), cx, cy

    def pattern_triangle(self, init_x, init_y, scale, angle):
        s3 = math.sqrt(3)
        c, s = math.cos(angle), math.sin(angle)
        cx = init_x + scale * s3 / 6.0 * c + scale / 2.0 * s
        cy = init_y + scale * s3 / 6.0 * s - scale / 2.0 * c
        pts = [
            (-scale * s3 / 6.0, scale / 2.0),
            (scale * s3 / 3.0, 0.0),
            (-scale * s3 / 6.0, -scale / 2.0),
        ]
        vertices = [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]
        return utils.interpolate_waypoints_line(vertices, self.waypoint_spacing, closed=True), cx, cy

    def pattern_c(self, init_x, init_y, scale, angle):
        r = scale / 2.0
        cx = init_x + r * math.cos(angle)
        cy = init_y + r * math.sin(angle)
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
        return utils.interpolate_waypoints_curve(vertices, r, "c", self.waypoint_spacing, centers=[(cx, cy)]), cx, cy

    def pattern_s(self, init_x, init_y, scale, angle):
        r = scale / 2.0
        c, s = math.cos(angle), math.sin(angle)
        cx = init_x + 2 * r * c
        cy = init_y + 2 * r * s
        n = 5
        vertices = []
        for i in range(n):
            theta = math.pi + math.pi * i / (n - 1)
            x_local = -r + r * math.cos(theta)
            y_local = r * math.sin(theta)
            vertices.append((cx + x_local * c - y_local * s, cy + x_local * s + y_local * c))
        for i in range(1, n):
            theta = math.pi - math.pi * i / (n - 1)
            x_local = r + r * math.cos(theta)
            y_local = r * math.sin(theta)
            vertices.append((cx + x_local * c - y_local * s, cy + x_local * s + y_local * c))
        return (
            utils.interpolate_waypoints_curve(
                vertices,
                r,
                "s",
                self.waypoint_spacing,
                centers=[(cx - r * c, cy - r * s), (cx + r * c, cy + r * s)],
            ),
            cx,
            cy,
        )

    def pattern_z(self, init_x, init_y, scale, angle):
        h = scale / 2.0
        c, s = math.cos(angle), math.sin(angle)
        cx = init_x + h * (c + s)
        cy = init_y + h * (s - c)
        pts = [(-h, h), (-h, -h), (h, h), (h, -h)]
        vertices = [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]
        return utils.interpolate_waypoints_line(vertices, self.waypoint_spacing, closed=False), cx, cy
