#!/usr/bin/env python3

import math

import utils


class PatternTarget:
    def __init__(self, labels_data, targets_num, grid_ctx, pattern_type="rectangle"):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

        # 轨迹图案参数
        self.pattern_type = pattern_type  # rectangle | triangle | z | c | s
        self.pattern_scale = 2.0  # 图案边长 (m)
        self.height_step = 0.05  # 高度层扫描步长 (m)

    def generate_targets_path(self):

        #
        # 1. 生成初始位置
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
        waypoints_2d = self.generate_pattern_2d(cx, cy, scale, self.pattern_type)

        z_min, z_max = utils.DEFAULT_HEIGHT_RANGE
        z = z_max
        while z >= z_min - 1e-9:
            targets_path = self._try_build_path(start_pos, waypoints_2d, z, all_bbox_ranges)
            if targets_path is not None:
                # 路径去重
                path_points = [n["pos"] for n in targets_path[1:]]
                pos_key = tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in path_points)

                seen_orders = self.grid_ctx.setdefault("seen_orders", set())
                if pos_key in seen_orders:
                    return []
                seen_orders.add(pos_key)
                return targets_path
            z = round(z - self.height_step, 10)

        return []

    def _try_build_path(self, start_pos, waypoints_2d, wz, all_bbox_ranges):

        first_wp = waypoints_2d[0]
        start_yaw = math.atan2(first_wp[1] - start_pos[1], first_wp[0] - start_pos[0])
        start_node = {"id": 0, "pos": start_pos, "yaw": start_yaw, "item": None}
        targets_path = [start_node]

        prev_pos = start_pos
        for wx, wy in waypoints_2d:
            cur_pos = [wx, wy, wz]

            # 安全检查 (pattern 只需确认地面支撑 + 不在 bbox 内)
            if not utils.check_ground_below(cur_pos, self.grid_ctx):
                return None
            if utils.is_inside_any_bbox(cur_pos, all_bbox_ranges):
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

        if len(targets_path) < 3:  # start + 至少 2 个航点
            return None

        return targets_path

    def generate_pattern_2d(self, cx, cy, scale, pattern_type):
        if pattern_type == "z":
            return self._pattern_z(cx, cy, scale)
        elif pattern_type == "c":
            return self._pattern_c(cx, cy, scale)
        elif pattern_type == "s":
            return self._pattern_s(cx, cy, scale)
        elif pattern_type == "triangle":
            return self._pattern_triangle(cx, cy, scale)
        else:  # rectangle (default)
            return self._pattern_rectangle(cx, cy, scale)

    # ---- 矩形 ----
    @staticmethod
    def _pattern_rectangle(cx, cy, scale):
        s = scale / 2.0
        return [
            (cx, cy + s),  # 上
            (cx + s, cy),  # 右
            (cx, cy - s),  # 下
            (cx - s, cy),  # 左
        ]

    # ---- Z 形 ----
    @staticmethod
    def _pattern_z(cx, cy, scale):
        s = scale / 2.0
        return [
            (cx - s, cy + s),  # 左上
            (cx + s, cy + s),  # 右上
            (cx - s, cy - s),  # 左下
            (cx + s, cy - s),  # 右下
        ]

    # ---- C 形 ----
    @staticmethod
    def _pattern_c(cx, cy, scale):
        r = scale / 2.0
        n = 8
        pts = []
        for i in range(n):
            theta = math.pi * 1.5 - math.pi * i / (n - 1)  # 270° → 90°
            pts.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
        return pts

    # ---- S 形 ----
    @staticmethod
    def _pattern_s(cx, cy, scale):
        r = scale / 4.0
        n = 10
        pts = []
        for i in range(n):
            t = i / (n - 1)  # 0 → 1
            theta = math.pi * 1.5 - t * 2 * math.pi  # 270° → -90°
            offset_x = (2 * t - 1) * r
            pts.append((cx + offset_x + r * math.cos(theta), cy + r * math.sin(theta)))
        return pts

    # ---- 三角形 ----
    @staticmethod
    def _pattern_triangle(cx, cy, scale):
        s = scale / 2.0
        return [
            (cx, cy + s),  # 顶点
            (cx - s * math.cos(math.pi / 6), cy - s * math.sin(math.pi / 6)),
            (cx + s * math.cos(math.pi / 6), cy - s * math.sin(math.pi / 6)),
        ]

    def generate_raw_prompts(self, group_id, targets_path):
        prompts = ["Group " + str(group_id)]
        prompts.append(f"{self.pattern_type} flight ({len(targets_path) - 1} waypoints)")
        return "\n".join(prompts)
