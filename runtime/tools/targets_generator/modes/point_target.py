#!/usr/bin/env python3

import math
import random

import numpy as np
import utils


class PointTarget:
    def __init__(self, labels_data, targets_num, grid_ctx, start_id=0):
        self.labels_data = labels_data
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx
        self.draw_yaw = True

    def generate_targets_path(self):

        #
        # 1. 生成初始位置
        #

        start_pos = utils.sample_start_position(self.grid_ctx, self.labels_data)
        if start_pos is None:
            return []

        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)

        min_dist, max_dist = utils.calc_distance_constraints(self.grid_ctx)

        #
        # 2. 回溯生成随机目标点序列
        #

        def backtrack(last_pos, depth):
            if depth == self.targets_num:
                return []

            for _ in range(100):
                cur_pos = self.generate_random_point()

                # Check 1: 位置安全检查
                if not utils.is_point_safe(cur_pos, all_bbox_ranges, self.grid_ctx):
                    continue

                # Check 2: 距离检查
                distance = float(np.linalg.norm(np.array(cur_pos) - np.array(last_pos)))
                if distance < min_dist or distance > max_dist:
                    continue

                # Check 3: 地面支撑检查
                if not utils.check_ground_below(cur_pos, self.grid_ctx):
                    continue

                # Check 4: 扰动容差区域安全检查
                if not utils.is_disturb_zone_safe(cur_pos, [0.20, 0.20, 0.0], all_bbox_ranges, self.grid_ctx):
                    continue

                result = backtrack(cur_pos, depth + 1)
                if result is not None:
                    return [cur_pos] + result

            return None

        path_points = backtrack(start_pos, 0)

        if path_points is None:
            return []

        #
        # 3. 构造路径节点
        #

        start_node = {"id": 0, "pos": start_pos, "item": None}
        targets_path = [start_node]

        prev_pos = start_pos
        for i, cur_pos in enumerate(path_points):
            cur_yaw = self.calculate_target_yaw(prev_pos, cur_pos)

            node = {
                "id": i + 1,
                "pos": cur_pos,
                "yaw": cur_yaw,
                "disturb": [0.20, 0.20, 0.0],
            }
            targets_path.append(node)
            prev_pos = cur_pos

        #
        # 4. 路径去重 (基于位置哈希, 四舍五入到小数点后 2 位)
        #

        pos_key = tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in path_points)

        seen_orders = self.grid_ctx.setdefault("seen_orders", set())
        if pos_key in seen_orders:
            return []
        seen_orders.add(pos_key)

        return targets_path

    def generate_raw_prompts(self, group_id, targets_path):
        prompts = ["Group " + str(group_id)]

        for node in targets_path[1:]:
            x, y, z = node["pos"]
            prompts.append(f"Move to ({x:.2f}, {y:.2f}, {z:.2f})")

        return "\n".join(prompts)

    def generate_random_point(self):
        # 在 label bbox 的 xy 2D 并集范围内随机采样一个点
        height_range = utils.DEFAULT_HEIGHT_RANGE

        # label bbox 的 xy 并集边界 (首次计算后缓存)
        bounds = self.grid_ctx.get("label_xy_bounds")
        if bounds is None:
            xmin_all, xmax_all = float("inf"), float("-inf")
            ymin_all, ymax_all = float("inf"), float("-inf")
            for items in self.labels_data.values():
                for item in items:
                    xc, yc, _ = utils.get_bbox_coords(item["bbox"])
                    xmin_all = min(xmin_all, min(xc))
                    xmax_all = max(xmax_all, max(xc))
                    ymin_all = min(ymin_all, min(yc))
                    ymax_all = max(ymax_all, max(yc))
            bounds = (xmin_all, xmax_all, ymin_all, ymax_all)
            self.grid_ctx["label_xy_bounds"] = bounds

        x_min, x_max, y_min, y_max = bounds
        wx = random.uniform(x_min, x_max)
        wy = random.uniform(y_min, y_max)
        wz = random.uniform(*height_range)
        return [wx, wy, wz]

    @staticmethod
    def calculate_target_yaw(p1, p2):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return math.atan2(dy, dx)
