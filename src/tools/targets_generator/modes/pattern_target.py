#!/usr/bin/env python3

import math
import random

import utils


class PatternTarget:
    def __init__(self, labels_data, targets_num, grid_ctx, pattern_type="rect"):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

        # 轨迹图案参数
        # self.pattern_type = pattern_type  # rect | tri | z | s | c
        self.pattern_type = "rect"
        self.pattern_scale = 2.0  # 图案边长 (m)
        self.height_step = 0.05  # 高度层扫描步长 (m)

    def generate_targets_path(self):

        #
        # 1. 采样起点
        #

        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return []

        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)

        #
        # 2. 扫描高度层, 寻找安全的图案航点
        #

        scale = self.pattern_scale
        cx, cy = start_pos[0], start_pos[1]
        # 每组随机旋转角 (全部图案使用), 0~π 覆盖全部不同朝向
        angle = random.uniform(0.0, math.pi)
        waypoints_2d = self.generate_pattern_2d(cx, cy, scale, self.pattern_type, angle)

        z_min, z_max = utils.DEFAULT_HEIGHT_RANGE

        # 高度层扫描顺序: 从中间高度向上扫描至最高层, 再向下扫描至最低层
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

        # 闭合图案 (矩形/三角形) 闭环回起点, 开放图案 (Z/C/S) 画完即止
        closed = self.pattern_type in ("rect", "tri")
        for wz in z_levels:
            targets_path = self.try_build_path(waypoints_2d, wz, all_bbox_ranges, closed=closed)
            if targets_path is not None:
                # 路径去重 (含起点)
                path_points = [n["pos"] for n in targets_path]
                pos_key = tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in path_points)

                seen_orders = self.grid_ctx.setdefault("seen_orders", set())
                if pos_key in seen_orders:
                    return []
                seen_orders.add(pos_key)
                return targets_path

        return []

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

    def generate_raw_prompts(self, group_id, targets_path):
        prompts = ["Group " + str(group_id)]
        prompts.append(f"{self.pattern_type} flight ({len(targets_path) - 1} waypoints)")
        return "\n".join(prompts)
