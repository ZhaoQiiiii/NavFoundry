#!/usr/bin/env python3

import math
import random

import utils


class PatternTarget:
    PATTERN_TYPES = ["rect", "tri", "z", "s", "c"]

    def __init__(self, labels_data, targets_num, grid_ctx, pattern_types=None):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

        # 轨迹图案参数
        self.pattern_types = pattern_types if pattern_types else self.PATTERN_TYPES
        self.pattern_scale = 1.5  # 图案边长 (m)
        self.height_step = 0.05  # 高度层扫描步长 (m)
        self.waypoint_spacing = 0.2  # 航点间距 (m), 在顶点间线性插值

    def build_height_levels(self):
        z_min, z_max = utils.DEFAULT_HEIGHT_RANGE
        z_mid = (z_min + z_max) / 2.0
        z_levels = []
        z = z_mid
        while z <= z_max + 1e-9:
            z_levels.append(z)
            z = round(z + self.height_step, 10)
        z = round(z_mid - self.height_step, 10)
        while z >= z_min - 1e-9:
            z_levels.append(z)
            z = round(z - self.height_step, 10)
        return z_levels

    def interpolate_waypoints(self, vertices, spacing, closed=False):
        """在相邻顶点间按间距线性插值。

        闭环图案不插值最后一段 (vertices[-2]→vertices[-1]),
        该段由 try_build_path 的闭合逻辑处理。
        """
        if len(vertices) < 2 or spacing <= 0:
            return vertices

        result = [vertices[0]]
        n = len(vertices)
        end_idx = n - 1 if closed else n

        for i in range(end_idx - 1):
            p1 = vertices[i]
            p2 = vertices[i + 1]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            seg_len = math.sqrt(dx * dx + dy * dy)
            n_seg = max(1, int(math.ceil(seg_len / spacing)))
            for j in range(1, n_seg + 1):
                t = j / n_seg
                result.append((p1[0] + dx * t, p1[1] + dy * t))

        if closed:
            result.append(vertices[-1])

        return result

    def try_single_pattern(self, pattern_type, cx, cy, angle, all_bbox_ranges, z_levels):
        scale = self.pattern_scale
        vertices_2d = self.generate_pattern_2d(cx, cy, scale, pattern_type, angle)
        closed = pattern_type in ("rect", "tri")
        waypoints_2d = self.interpolate_waypoints(vertices_2d, self.waypoint_spacing, closed=closed)
        for wz in z_levels:
            targets_path = self.try_build_path(waypoints_2d, wz, all_bbox_ranges, closed=closed)
            if targets_path is not None:
                return targets_path
        return None

    def generate_all_patterns(self):
        # 1. 采样起点 (所有图案共用)
        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return None

        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)
        cx, cy = start_pos[0], start_pos[1]
        angle = random.uniform(0.0, math.pi)

        z_levels = self.build_height_levels()

        # 2. 逐图案生成
        results = {}
        for pt in self.pattern_types:
            path = self.try_single_pattern(pt, cx, cy, angle, all_bbox_ranges, z_levels)
            if path is None:
                return None  # 任一图案失败 → 整组作废
            results[pt] = path

        # 3. 去重 (5 个图案路径联合 hash)
        all_positions = []
        for pt in self.pattern_types:
            all_positions.extend(n["pos"] for n in results[pt])
        pos_key = tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in all_positions)

        seen_orders = self.grid_ctx.setdefault("seen_orders", set())
        if pos_key in seen_orders:
            return None
        seen_orders.add(pos_key)

        return results

    def try_build_path(self, waypoints_2d, wz, all_bbox_ranges, closed=True):
        if closed:
            # 闭环路径: 起点 = 最后一个航点, 末尾回到起点
            start_wp = waypoints_2d[-1]
            body_wps = waypoints_2d[:-1]
        else:
            # 开放路径: 起点 = 第一个航点, 末尾不闭环
            start_wp = waypoints_2d[0]
            body_wps = waypoints_2d[1:]

        start_pos = [start_wp[0], start_wp[1], wz]

        # 起点安全检查 (与 object 模式目标点检查同步)
        if not utils.check_ground_below(start_pos, self.grid_ctx):
            return None
        if not utils.is_point_safe(start_pos, all_bbox_ranges, self.grid_ctx):
            return None
        if not utils.is_disturb_zone_safe(start_pos, [0.20, 0.20, 0.0], all_bbox_ranges, self.grid_ctx):
            return None

        # 起点 yaw 指向下一个航点
        next_wp = body_wps[0]
        start_yaw = math.atan2(next_wp[1] - start_wp[1], next_wp[0] - start_wp[0])
        start_node = {"id": 0, "pos": start_pos, "yaw": start_yaw, "item": None}
        targets_path = [start_node]

        prev_pos = start_wp
        for wx, wy in body_wps:
            cur_pos = [wx, wy, wz]

            # 安全检查
            if not utils.check_ground_below(cur_pos, self.grid_ctx):
                return None
            if not utils.is_point_safe(cur_pos, all_bbox_ranges, self.grid_ctx):
                return None
            if not utils.is_disturb_zone_safe(cur_pos, [0.20, 0.20, 0.0], all_bbox_ranges, self.grid_ctx):
                return None

            # 可视性检查: 上一航点 → 当前航点连线无遮挡
            prev_pos_3d = [prev_pos[0], prev_pos[1], wz]
            if not utils.check_point_visibility(
                prev_pos_3d, cur_pos, self.grid_ctx, neighbor_check=utils.DEFAULT_NEIGHBOR_CHECK
            ):
                return None

            cur_yaw = math.atan2(wy - prev_pos[1], wx - prev_pos[0])

            node = {
                "id": len(targets_path),
                "pos": cur_pos,
                "yaw": cur_yaw,
                "disturb": [0.20, 0.20, 0.0],
            }
            targets_path.append(node)
            prev_pos = cur_pos

        if closed:
            # 闭环: 最后一个航点 = 起点 (图案闭合, 回到起点)
            last_pos_3d = [prev_pos[0], prev_pos[1], wz]
            start_pos_3d = [start_wp[0], start_wp[1], wz]
            if not utils.check_point_visibility(
                last_pos_3d, start_pos_3d, self.grid_ctx, neighbor_check=utils.DEFAULT_NEIGHBOR_CHECK
            ):
                return None

            cur_yaw = math.atan2(start_wp[1] - prev_pos[1], start_wp[0] - prev_pos[0])
            node = {
                "id": len(targets_path),
                "pos": [start_wp[0], start_wp[1], wz],
                "yaw": cur_yaw,
                "disturb": [0.20, 0.20, 0.0],
            }
            targets_path.append(node)

        if len(targets_path) < 3:  # start + 至少 2 个航点
            return None

        return targets_path

    def generate_pattern_2d(self, cx, cy, scale, pattern_type, angle):
        if pattern_type == "z":
            return self.pattern_z(cx, cy, scale, angle)
        elif pattern_type == "c":
            return self.pattern_c(cx, cy, scale, angle)
        elif pattern_type == "s":
            return self.pattern_s(cx, cy, scale, angle)
        elif pattern_type == "tri":
            return self.pattern_triangle(cx, cy, scale, angle)
        else:  # rect (default)
            return self.pattern_rectangle(cx, cy, scale, angle)

    @staticmethod
    def pattern_rectangle(cx, cy, scale, angle):
        s = scale / 2.0
        pts = [(0, s), (s, 0), (0, -s), (-s, 0)]  # 上/右/下/左 (相对中心)
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]

    @staticmethod
    def pattern_triangle(cx, cy, scale, angle):
        s = scale / 2.0
        pts = [
            (0, s),  # 顶点
            (-s * math.cos(math.pi / 6), -s * math.sin(math.pi / 6)),  # 左下
            (s * math.cos(math.pi / 6), -s * math.sin(math.pi / 6)),  # 右下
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
        pts = [(-s, s), (s, s), (-s, -s), (s, -s)]  # 左上/右上/左下/右下 (相对中心)
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]

    @staticmethod
    def pattern_s(cx, cy, scale, angle):
        # S 形 = 上 C (左半圆, 圆心 (0, +r)) + 下 C (右半圆, 圆心 (0, -r)),
        # 两个半圆在腰部 (中心点) 相接; 半径 r = scale / 4, 总高 4r, 总宽 2r
        r = scale / 4.0
        n = 5
        pts = []
        # 上 C: θ 90° → 270° (顶部 → 腰部), 弧凸向左
        for i in range(n):
            theta = math.pi / 2 + math.pi * i / (n - 1)
            pts.append((r * math.cos(theta), r + r * math.sin(theta)))
        # 下 C: θ 90° → -90° (腰部 → 底部), 弧凸向右, 跳过腰部重复点
        for i in range(1, n):
            theta = math.pi / 2 - math.pi * i / (n - 1)
            pts.append((r * math.cos(theta), -r + r * math.sin(theta)))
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
            theta = math.pi * 1.5 - math.pi * i / (n - 1)  # 270° → 90° (相对中心)
            pts.append((r * math.cos(theta), r * math.sin(theta)))
        return [
            (
                cx + x * math.cos(angle) - y * math.sin(angle),
                cy + x * math.sin(angle) + y * math.cos(angle),
            )
            for x, y in pts
        ]

    def generate_raw_prompts(self, group_id, results):
        prompts = ["Group " + str(group_id)]
        for pt in self.pattern_types:
            targets_path = results[pt]
            prompts.append(f"#P {pt} ({len(targets_path) - 1} waypoints)")
        return "\n".join(prompts)
