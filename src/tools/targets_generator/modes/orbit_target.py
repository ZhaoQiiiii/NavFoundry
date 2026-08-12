#!/usr/bin/env python3

import math

import utils


class OrbitTarget:
    def __init__(self, labels_data, targets_num, grid_ctx, start_id=0):
        self.labels_data = labels_data
        self.grid_ctx = grid_ctx
        self.draw_yaw = True

        # 环绕参数
        self.n_waypoints = 12  # 圆周上均匀航点数 (30° 间隔)
        self.radius_step = 0.3  # 同心圆半径递减步长 (m)
        self.height_deltas = [0.0, 0.05, -0.05, 0.1, -0.1]  # 高度偏移量, 中心优先交替上下
        self.max_orbit_radius = 3.0  # 最大环绕半径 (m)
        self.orbit_min_waypoints = 4  # 最少航点数 (4 × 30° = 90° 覆盖)

    def generate_targets_path(self):
        all_bbox_ranges = utils.extract_bbox_ranges(self.labels_data)
        used_ids = self.grid_ctx.setdefault("used_item_ids", set())
        usage_count = self.grid_ctx.setdefault("item_usage_count", {})

        for label, items in self.labels_data.items():
            items_sorted = sorted(items, key=lambda x: usage_count.get(x["ins_id"], 0))

            for item in items_sorted:
                item_id = item["ins_id"]
                if item_id in used_ids:
                    continue

                bbox = item["bbox"]
                center_x, center_y, center_z = utils.get_bbox_center(bbox)
                x_coords, y_coords, _ = utils.get_bbox_coords(bbox)
                size_x = max(x_coords) - min(x_coords)
                size_y = max(y_coords) - min(y_coords)
                disturb = utils.calc_disturb(item)

                bbox_diag = math.hypot(size_x, size_y)
                r_min = bbox_diag / 2.0 + 0.5
                r_max = self.max_orbit_radius
                if r_max <= r_min:
                    continue

                other_bboxes = [b for b in all_bbox_ranges if b["ins_id"] != item_id]
                ref_pos = [center_x + r_max, center_y, center_z]

                winner, _, _ = self.scan_orbit_layers(
                    center_x, center_y, center_z, r_min, r_max, item, other_bboxes, ref_pos
                )
                if winner is None:
                    continue

                start_pos = winner[0][1]
                start_yaw = winner[0][2]
                waypoints = winner[1:]

                if len(waypoints) < self.orbit_min_waypoints - 1:
                    continue

                start_node = {"id": 0, "pos": start_pos, "yaw": start_yaw, "item": None}
                targets_path = [start_node]
                for i, (_, wp_pos, wp_yaw) in enumerate(waypoints):
                    node = {
                        "id": i + 1,
                        "pos": wp_pos,
                        "yaw": wp_yaw,
                        "item": {"label": label, "ins_id": item_id, "bbox": bbox},
                        "disturb": disturb,
                    }
                    targets_path.append(node)

                used_ids.add(item_id)
                usage_count[item_id] = usage_count.get(item_id, 0) + 1
                for other in self.labels_data.get(label, []):
                    oid = other["ins_id"]
                    if oid != item_id:
                        usage_count[oid] = usage_count.get(oid, 0) + 1

                return targets_path, (center_x, center_y, center_z)

        used_ids.clear()
        return [], None

    def generate_raw_prompts(self, group_id, targets_path):
        item_label = targets_path[1]["item"]["label"]
        item_id = targets_path[1]["item"]["ins_id"]
        return "\n".join(["Group " + str(group_id), f"Orbit around {item_label} #{item_id}"])

    def is_waypoint_safe(self, wp, item, other_bboxes):
        pos = wp[1]
        if utils.is_inside_any_bbox(pos, other_bboxes):
            return False
        if not utils.check_ground_below(pos, self.grid_ctx):
            return False
        if not utils.check_item_visibility(pos, item, self.grid_ctx, neighbor_check=utils.DEFAULT_NEIGHBOR_CHECK):
            return False
        return True

    def scan_orbit_layers(self, cx, cy, cz, r_min, r_max, item, other_bboxes, start_pos):
        r = r_max
        while r >= r_min - 1e-9:
            for dh in self.height_deltas:
                h = cz + dh
                all_wps = self.generate_circle_waypoints(cx, cy, h, r, self.n_waypoints)
                n = len(all_wps)

                best_i = min(
                    range(n),
                    key=lambda i: (start_pos[0] - all_wps[i][1][0]) ** 2 + (start_pos[1] - all_wps[i][1][1]) ** 2,
                )

                ccw_count = 0
                for offset in range(n):
                    if self.is_waypoint_safe(all_wps[(best_i + offset) % n], item, other_bboxes):
                        ccw_count += 1
                    else:
                        break

                cw_count = 0
                for offset in range(n):
                    if self.is_waypoint_safe(all_wps[(best_i - offset + n) % n], item, other_bboxes):
                        cw_count += 1
                    else:
                        break

                max_count = max(ccw_count, cw_count)
                if max_count >= self.orbit_min_waypoints:
                    if ccw_count >= cw_count:
                        winner = [all_wps[(best_i + i) % n] for i in range(ccw_count)]
                    else:
                        winner = [all_wps[(best_i - i + n) % n] for i in range(cw_count)]
                    return winner, r, h

            r = round(r - self.radius_step, 10)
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
