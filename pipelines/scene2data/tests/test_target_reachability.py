"""目标点安全掩码、扰动区域与 6 邻域可达性查询。"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
UTILS = REPO_ROOT / "pipelines/scene2data/tools/targets_generator/utils.py"
MESH_GRID = REPO_ROOT / "pipelines/scene2data/tools/targets_generator/mesh_grid.py"
RESOLUTION = 0.1


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


utils = load_module(UTILS, "target_utils_under_test")
mesh_grid = load_module(MESH_GRID, "target_mesh_grid_for_reachability")


def make_ctx(
    occ_inflated,
    origin=(0.0, 0.0, 0.0),
    resolution=RESOLUTION,
    *,
    navigation_mask=None,
    floor_mask=None,
):
    occ_inflated = np.asarray(occ_inflated, dtype=bool)
    dims = occ_inflated.shape
    if navigation_mask is None:
        navigation_mask = np.ones(dims, dtype=bool)
    if floor_mask is None:
        floor_mask = np.zeros(dims, dtype=bool)
        floor_mask[:, :, 0] = occ_inflated[:, :, 0]
    return {
        "occ": occ_inflated.copy(),
        "occ_inflated": occ_inflated,
        "origin": np.asarray(origin, dtype=np.float64),
        "resolution": resolution,
        "dims": dims,
        "navigation_mask": np.asarray(navigation_mask, dtype=bool),
        "floor_mask": np.asarray(floor_mask, dtype=bool),
    }


def inflated_ctx(
    raw_occ, origin=(0.0, 0.0, 0.0), steps=3, *, navigation_mask=None, floor_mask=None
):
    raw_occ = np.asarray(raw_occ, dtype=bool)
    if floor_mask is None:
        # 地板支撑必须来自原始覆盖，不能来自已膨胀的障碍
        floor_mask = np.zeros(raw_occ.shape, dtype=bool)
        floor_mask[:, :, 0] = raw_occ[:, :, 0]
    return make_ctx(
        mesh_grid.inflate_obstacles(raw_occ, steps=steps),
        origin=origin,
        navigation_mask=navigation_mask,
        floor_mask=floor_mask,
    )


def wall_ctx(door=None):
    """61×61×31 栅格：k=0 地板 + x=30 单格墙，door=(y0,y1) 为全高门洞。"""
    raw = np.zeros((61, 61, 31), dtype=bool)
    raw[:, :, 0] = True
    raw[30, :, 1:] = True
    if door is not None:
        y0, y1 = door
        raw[30, y0 : y1 + 1, 1:] = False
    return inflated_ctx(raw)


def voxel_center(ctx, index):
    return np.asarray(ctx["origin"], dtype=np.float64) + (np.asarray(index) + 0.5) * ctx["resolution"]


def path_nodes(positions):
    return [
        {"id": index, "pos": list(position), "yaw": 0.0, "disturb": [0.20, 0.20, 0.0]}
        for index, position in enumerate(positions)
    ]


class ReachabilityTests(unittest.TestCase):
    def setUp(self):
        self.left = [1.05, 3.05, 1.05]
        self.right = [5.05, 3.05, 1.05]

    def test_wall_without_door_disconnects(self):
        ctx = wall_ctx()
        utils.prepare_navigation_space(ctx)
        self.assertFalse(utils.are_points_connected(self.left, self.right, ctx))

    def test_wide_door_preserves_detour(self):
        ctx = wall_ctx(door=(25, 36))
        utils.prepare_navigation_space(ctx)
        self.assertTrue(utils.are_points_connected(self.left, self.right, ctx))

    def test_door_too_narrow_after_inflation_disconnects(self):
        ctx = wall_ctx(door=(28, 32))
        utils.prepare_navigation_space(ctx)
        self.assertFalse(utils.are_points_connected(self.left, self.right, ctx))

    def test_diagonal_only_contact_is_not_connected(self):
        from scipy import ndimage

        # 24x24 栅格上两个 5x5 自由块只在角点 (11,11)/(12,12) 对角接触；
        # 放大栅格使端点扰动区域远离域外边界。
        free = {(x, y) for x in range(7, 12) for y in range(7, 12)} | {
            (x, y) for x in range(12, 17) for y in range(12, 17)
        }

        def chebyshev(point, other):
            return max(abs(point[0] - other[0]), abs(point[1] - other[1]))

        pattern = np.array(
            [
                [min(chebyshev((x, y), p) for p in free) >= 2 for y in range(24)]
                for x in range(24)
            ],
            dtype=bool,
        )
        occ_inflated = np.zeros((24, 24, 31), dtype=bool)
        occ_inflated[:, :, 0] = True
        occ_inflated[:, :, 1:] = pattern[:, :, None]
        ctx = make_ctx(occ_inflated)
        utils.prepare_navigation_space(ctx)

        u_world = [0.95, 0.95, 1.05]  # 体素 (9,9,10)，zone == A
        v_world = [1.45, 1.45, 1.05]  # 体素 (14,14,10)，zone == B
        self.assertTrue(utils.is_disturb_zone_safe(u_world, [0.2, 0.2, 0.0], ctx))
        self.assertTrue(utils.is_disturb_zone_safe(v_world, [0.2, 0.2, 0.0], ctx))
        self.assertEqual(int(ctx["component_labels"][9, 9, 10]), 1)
        self.assertEqual(int(ctx["component_labels"][14, 14, 10]), 2)
        self.assertFalse(utils.are_points_connected(u_world, v_world, ctx))

        # 26 邻域对照：证明该用例区分的是 6/26 连通，而不是扰动区域不安全
        labels26 = ndimage.label(
            ctx["safe_mask"], structure=ndimage.generate_binary_structure(3, 3)
        )[0]
        ctx26 = dict(ctx, component_labels=labels26)
        self.assertEqual(int(labels26[9, 9, 10]), int(labels26[14, 14, 10]))
        self.assertTrue(utils.are_points_connected(u_world, v_world, ctx26))

    def test_route_above_target_height_range_is_allowed(self):
        raw = np.zeros((61, 61, 61), dtype=bool)
        raw[:, :, 0] = True
        raw[30, :, 1:19] = True  # 矮墙顶约 1.85 m，原始地板支撑仍允许更高绕行
        ctx = inflated_ctx(raw)
        utils.prepare_navigation_space(ctx)
        left = [1.05, 3.05, 1.55]
        right = [5.05, 3.05, 1.55]
        self.assertTrue(utils.are_points_connected(left, right, ctx))
        # 端点在 [1,2] m，但整条连通路径可高于 2.0 m
        self.assertFalse(utils.is_point_safe([3.05, 3.05, 2.15], ctx))
        self.assertTrue(utils.is_point_safe([3.05, 3.05, 2.35], ctx))

    def test_unsupported_point_is_rejected(self):
        raw = np.zeros((61, 61, 31), dtype=bool)
        raw[:, :, 0] = True
        raw[20:30, 20:30, 0] = False
        ctx = inflated_ctx(raw)
        utils.prepare_navigation_space(ctx)
        hole_center = voxel_center(ctx, (25, 25, 10))
        supported = [1.05, 5.05, 1.05]
        self.assertFalse(utils.check_ground_below(hole_center, ctx))
        self.assertFalse(utils.is_point_safe(hole_center, ctx))
        self.assertFalse(utils.is_disturb_zone_safe(hole_center, [0.2, 0.2, 0.0], ctx))
        self.assertFalse(utils.are_points_connected(supported, hole_center, ctx))


class ExcludePointTests(unittest.TestCase):
    def test_exclusion_file_skips_bad_lines_and_matches_radius(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "failures.jsonl"
            path.write_text(
                "\n".join([
                    json.dumps({
                        "target": {"x": 3.0, "y": -0.2, "z": 1.7},
                        "radius_m": 1.5,
                    }),
                    "not-json",
                    json.dumps({"target": {"x": "bad"}}),
                    json.dumps({
                        "target": {"x": -1.0, "y": 2.0, "z": 1.5},
                        "radius_m": 0.75,
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            exclusions = utils.load_exclude_points(path)
            self.assertEqual(len(exclusions), 2)
            self.assertTrue(utils.is_point_excluded(
                [3.4, -0.1, 1.7], exclusions))
            self.assertFalse(utils.is_point_excluded(
                [5.0, -0.1, 1.7], exclusions))
            self.assertTrue(utils.is_point_excluded(
                [-1.2, 2.1, 1.5], exclusions))

    def test_missing_file_is_empty(self):
        self.assertEqual(
            utils.load_exclude_points("/tmp/does-not-exist-zw.jsonl"), [])


class DisturbanceZoneTests(unittest.TestCase):
    def make_obstacle_ctx(self):
        raw = np.zeros((41, 41, 31), dtype=bool)
        raw[:, :, 0] = True
        raw[10, 10, 10] = True
        ctx = make_ctx(raw)
        utils.prepare_navigation_space(ctx)
        return ctx

    def test_rectangle_interior_obstacle_rejects_even_if_corners_safe(self):
        ctx = self.make_obstacle_ctx()
        pos = [1.05, 1.05, 1.05]
        corners = [
            [pos[0] + dx, pos[1] + dy, pos[2]]
            for dx in (-0.2, 0.2)
            for dy in (-0.2, 0.2)
        ]
        for corner in corners:
            self.assertTrue(utils.is_point_safe(corner, ctx), corner)
        self.assertFalse(utils.is_disturb_zone_safe(pos, [0.2, 0.2, 0.0], ctx))

        away = [2.05, 2.05, 1.05]
        self.assertTrue(utils.is_disturb_zone_safe(away, [0.2, 0.2, 0.0], ctx))

    def test_zone_outside_map_is_rejected(self):
        ctx = self.make_obstacle_ctx()
        pos = [0.15, 1.05, 1.05]
        # 域边界净空本身已拒绝贴近数组边缘的点；完整 zone 同样拒绝
        self.assertFalse(utils.is_point_safe(pos, ctx))
        self.assertFalse(utils.is_disturb_zone_safe(pos, [0.2, 0.2, 0.0], ctx))

    def test_zone_rejects_unsupported_region(self):
        raw = np.zeros((61, 61, 31), dtype=bool)
        raw[:, :, 0] = True
        raw[20:30, 20:30, 0] = False
        ctx = inflated_ctx(raw)
        utils.prepare_navigation_space(ctx)
        hole_center = voxel_center(ctx, (25, 25, 10))
        self.assertFalse(utils.is_disturb_zone_safe(hole_center, [0.2, 0.2, 0.0], ctx))


class VirtualBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = np.zeros((41, 41, 80), dtype=bool)
        raw[:, :, 2] = True
        raw[:, :, 70] = True
        floor = np.zeros_like(raw)
        floor[:, :, 2] = True
        floor[:, :, 70] = True
        cls.ctx = inflated_ctx(raw, origin=(0.0, 0.0, -2.0), floor_mask=floor)
        utils.prepare_navigation_space(cls.ctx)

    def test_lower_boundary_is_strict(self):
        self.assertTrue(utils.is_point_safe(voxel_center(self.ctx, (20, 20, 9)), self.ctx))
        self.assertFalse(utils.is_point_safe(voxel_center(self.ctx, (20, 20, 8)), self.ctx))

    def test_upper_boundary_is_strict(self):
        self.assertTrue(utils.is_point_safe(voxel_center(self.ctx, (20, 20, 75)), self.ctx))
        self.assertFalse(utils.is_point_safe(voxel_center(self.ctx, (20, 20, 76)), self.ctx))


class ConnectivityStructureTests(unittest.TestCase):
    def test_prepare_navigation_space_labels_with_six_neighbors(self):
        ctx = make_ctx(np.zeros((7, 7, 7), dtype=bool))
        captured = {}
        real_label = utils.ndimage.label

        def recording_label(input, structure=None, *args, **kwargs):
            captured["structure"] = np.asarray(structure)
            return real_label(input, structure=structure, *args, **kwargs)

        utils.ndimage.label = recording_label
        try:
            utils.prepare_navigation_space(ctx)
        finally:
            utils.ndimage.label = real_label

        expected = utils.ndimage.generate_binary_structure(3, 1)
        self.assertIn("structure", captured)
        self.assertTrue(np.array_equal(captured["structure"], expected))


class LegacyOccRemovalTests(unittest.TestCase):
    def test_utils_no_longer_exposes_occ_loader(self):
        self.assertFalse(hasattr(utils, "read_occ_file"))
        self.assertFalse(hasattr(utils, "load_occ_grid"))

    def test_segment_supercover_includes_crossed_voxel(self):
        ctx = make_ctx(np.zeros((21, 21, 21), dtype=bool))
        p0 = np.array([0.55, 1.05, 1.05])
        p1 = np.array([1.45, 1.05, 1.05])
        voxels = set(utils._supercover_segment(p0, p1, ctx))
        self.assertIn((10, 10, 10), voxels)
        self.assertIn((5, 10, 10), voxels)
        self.assertIn((14, 10, 10), voxels)


class NavigationDomainConstraintTests(unittest.TestCase):
    """导航域必须参与点安全、扰动区域、连通查询与目标池。"""

    def flat_ctx(self, navigation_mask, shape=(41, 41, 31), origin=(0.0, 0.0, 0.0)):
        floor = np.zeros(shape, dtype=bool)
        floor[:, :, 0] = True
        return make_ctx(
            np.zeros(shape, dtype=bool),
            origin=origin,
            navigation_mask=navigation_mask,
            floor_mask=floor,
        )

    def test_supported_point_outside_domain_is_rejected(self):
        navigation = np.zeros((41, 41, 31), dtype=bool)
        navigation[:20, :, :] = True
        ctx = self.flat_ctx(navigation)
        utils.prepare_navigation_space(ctx)

        inside = voxel_center(ctx, (10, 20, 10))
        outside = voxel_center(ctx, (30, 20, 10))
        self.assertTrue(utils.check_ground_below(outside, ctx))
        self.assertTrue(utils.is_point_safe(inside, ctx))
        self.assertFalse(utils.is_point_safe(outside, ctx))
        self.assertFalse(utils.is_disturb_zone_safe(outside, [0.2, 0.2, 0.0], ctx))
        self.assertFalse(utils.are_points_connected(inside, outside, ctx))

    def test_disturbance_crossing_domain_is_rejected(self):
        navigation = np.zeros((41, 41, 31), dtype=bool)
        navigation[:13, :, :] = True
        ctx = self.flat_ctx(navigation)
        utils.prepare_navigation_space(ctx)

        pos = voxel_center(ctx, (11, 20, 10))
        low, high = utils._zone_voxel_range(pos, [0.2, 0.2, 0.0], ctx)
        self.assertGreater(high[0], 12)
        self.assertFalse(utils.is_disturb_zone_safe(pos, [0.2, 0.2, 0.0], ctx))

        deeper = voxel_center(ctx, (6, 20, 10))
        self.assertTrue(utils.is_disturb_zone_safe(deeper, [0.2, 0.2, 0.0], ctx))

    def test_route_cannot_detour_through_unknown(self):
        shape = (41, 41, 31)
        floor = np.zeros(shape, dtype=bool)
        floor[:, :, 0] = True
        navigation = np.zeros(shape, dtype=bool)
        navigation[2:13, :, :] = True
        navigation[28:39, :, :] = True
        ctx = make_ctx(
            np.zeros(shape, dtype=bool), navigation_mask=navigation, floor_mask=floor
        )
        utils.prepare_navigation_space(ctx)

        left = voxel_center(ctx, (6, 20, 10))
        right = voxel_center(ctx, (34, 20, 10))
        self.assertTrue(utils.is_point_safe(left, ctx))
        self.assertTrue(utils.is_point_safe(right, ctx))
        self.assertFalse(utils.are_points_connected(left, right, ctx))

        open_ctx = make_ctx(
            np.zeros(shape, dtype=bool),
            navigation_mask=np.ones(shape, dtype=bool),
            floor_mask=floor,
        )
        utils.prepare_navigation_space(open_ctx)
        self.assertTrue(utils.are_points_connected(left, right, open_ctx))

    def test_missing_domain_is_an_error(self):
        ctx = {
            "occ": np.zeros((7, 7, 7), dtype=bool),
            "occ_inflated": np.zeros((7, 7, 7), dtype=bool),
            "origin": np.zeros(3),
            "resolution": RESOLUTION,
            "dims": (7, 7, 7),
        }
        with self.assertRaises(ValueError):
            utils.prepare_navigation_space(ctx)

    def test_navigation_boundary_uses_three_step_kernel_plus_clearance(self):
        navigation = np.zeros((41, 41, 31), dtype=bool)
        navigation[10:30, :, :] = True
        ctx = self.flat_ctx(navigation)
        utils.prepare_navigation_space(ctx)

        self.assertFalse(utils.is_point_safe(voxel_center(ctx, (13, 20, 10)), ctx))
        self.assertTrue(utils.is_point_safe(voxel_center(ctx, (14, 20, 10)), ctx))

    def test_negative_origin_maps_domain_indices_correctly(self):
        navigation = np.zeros((41, 41, 31), dtype=bool)
        navigation[10:30, 10:30, :] = True
        ctx = self.flat_ctx(navigation, origin=(-2.0, -2.0, 0.0))
        utils.prepare_navigation_space(ctx)

        self.assertTrue(utils.is_point_safe(voxel_center(ctx, (20, 20, 10)), ctx))
        self.assertFalse(utils.is_point_safe(voxel_center(ctx, (5, 20, 10)), ctx))

    def test_target_pool_contains_only_safe_height_band_voxels(self):
        ctx = wall_ctx(door=(25, 36))
        utils.prepare_navigation_space(ctx)
        pool = ctx["target_pool"]

        self.assertEqual(pool.shape[1], 3)
        self.assertEqual(pool.dtype, np.int64)
        self.assertGreater(len(pool), 0)
        self.assertTrue(
            np.all(ctx["safe_mask"][pool[:, 0], pool[:, 1], pool[:, 2]])
        )

        res = ctx["resolution"]
        origin = np.asarray(ctx["origin"], dtype=np.float64)
        z_low = origin[2] + pool[:, 2] * res
        z_high = z_low + res
        self.assertTrue(np.all(z_high > 1.0))
        self.assertTrue(np.all(z_low < 2.0))


class OutputValidationTests(unittest.TestCase):
    """写出前的三位小数规范化必须重新检查完整路径。"""

    def open_ctx(self, shape=(81, 81, 31), occ=None):
        occ = np.zeros(shape, dtype=bool) if occ is None else np.asarray(occ, dtype=bool)
        floor = np.zeros(shape, dtype=bool)
        floor[:, :, 0] = True
        ctx = make_ctx(
            occ, navigation_mask=np.ones(shape, dtype=bool), floor_mask=floor
        )
        utils.prepare_navigation_space(ctx)
        return ctx

    def test_output_rounding_rechecks_full_zone(self):
        occ = np.zeros((81, 81, 31), dtype=bool)
        occ[21, 20, 10] = True  # 其 1 格净空封住 x=20..22
        ctx = self.open_ctx(occ=occ)

        start = [6.15, 2.05, 1.05]
        target = [2.50001, 2.05, 1.05]
        self.assertTrue(utils.is_point_safe(target, ctx))
        self.assertTrue(utils.is_disturb_zone_safe(target, [0.2, 0.2, 0.0], ctx))
        self.assertTrue(utils.are_points_connected(start, target, ctx))

        self.assertIsNone(utils.validate_output_path(path_nodes([start, target]), ctx))

        # 取整后的点本身仍安全，失败来自完整扰动区域触及禁区
        rounded_target = [2.5, 2.05, 1.05]
        self.assertTrue(utils.is_point_safe(rounded_target, ctx))
        self.assertFalse(
            utils.is_disturb_zone_safe(rounded_target, [0.2, 0.2, 0.0], ctx)
        )

    def test_output_rounding_rechecks_distance(self):
        ctx = self.open_ctx()
        start = [3.05, 3.05, 1.05]
        target = [5.87845, 3.05, 1.05]

        min_dist, _ = utils.calc_distance_constraints(ctx)
        raw_distance = float(np.linalg.norm(np.array(target) - np.array(start)))
        rounded_target = [float(f"{value:.3f}") for value in target]
        rounded_distance = float(
            np.linalg.norm(np.array(rounded_target) - np.array(start))
        )
        self.assertGreaterEqual(raw_distance, min_dist)
        self.assertLess(rounded_distance, min_dist)

        # 除此之外两点都安全且连通
        self.assertTrue(utils.is_point_safe(rounded_target, ctx))
        self.assertTrue(
            utils.is_disturb_zone_safe(rounded_target, [0.2, 0.2, 0.0], ctx)
        )
        self.assertTrue(utils.are_points_connected(start, rounded_target, ctx))

        self.assertIsNone(utils.validate_output_path(path_nodes([start, target]), ctx))

    def test_validation_preserves_input_path(self):
        ctx = self.open_ctx()
        path = path_nodes([[3.05049, 3.05, 1.05], [6.05, 3.05, 1.05]])
        path[1]["yaw"] = 0.25
        snapshot = [dict(node, pos=list(node["pos"])) for node in path]

        normalized = utils.validate_output_path(path, ctx)

        self.assertIsNotNone(normalized)
        self.assertEqual(path, snapshot)
        self.assertIsNot(normalized, path)
        self.assertIsNot(normalized[0], path[0])
        self.assertEqual(normalized[0]["pos"], [3.05, 3.05, 1.05])
        self.assertEqual(normalized[1]["pos"], [6.05, 3.05, 1.05])
        self.assertEqual(normalized[1]["yaw"], 0.25)

    def test_valid_path_returns_three_decimal_positions(self):
        ctx = self.open_ctx()
        path = path_nodes(
            [[3.05049, 3.05049, 1.05049], [6.05049, 3.05049, 1.05049]]
        )
        normalized = utils.validate_output_path(path, ctx)

        self.assertIsNotNone(normalized)
        for node in normalized:
            for value in node["pos"]:
                self.assertEqual(value, float(f"{value:.3f}"))


def start_pool_ctx(x0, x1, y0, y1):
    """15×15×6 栅格，仅一块 5×5/3×3 的安全 XY 区域位于 z=1.05 m。"""
    dims = (15, 15, 6)
    safe_mask = np.zeros(dims, dtype=bool)
    safe_mask[x0:x1, y0:y1, 3] = True
    return {
        "occ": np.zeros(dims, dtype=bool),
        "occ_inflated": np.zeros(dims, dtype=bool),
        "origin": np.asarray([0.0, 0.0, 0.7], dtype=np.float64),
        "resolution": RESOLUTION,
        "dims": dims,
        "safe_mask": safe_mask,
        "target_pool": np.argwhere(safe_mask),
    }


class StartPoolFallbackTests(unittest.TestCase):
    def test_start_pool_falls_back_when_stride_misses_safe_region(self):
        ctx = start_pool_ctx(5, 10, 5, 10)

        start = utils.sample_start_position(ctx)

        self.assertIsNotNone(start)
        self.assertEqual(ctx["start_pool_source"], "safe_pool_fallback")
        self.assertEqual(utils.world_to_grid(start, ctx), (7, 7, 3))
        self.assertTrue(utils.is_point_safe(start, ctx))
        self.assertTrue(
            utils.is_disturb_zone_safe(start, utils.DEFAULT_DISTURB, ctx)
        )

    def test_fallback_rejects_unsafe_disturbance_zone(self):
        ctx = start_pool_ctx(6, 9, 6, 9)

        self.assertIsNone(utils.sample_start_position(ctx))
        self.assertEqual(ctx["start_pool_source"], "empty")

    def test_fallback_preserves_used_and_tried_starts(self):
        ctx = start_pool_ctx(5, 10, 5, 10)
        start = utils.sample_start_position(ctx)
        self.assertIsNotNone(start)
        key = tuple(round(value, 4) for value in start)

        ctx.setdefault("used_start_positions", set()).add(key)
        self.assertIsNone(utils.sample_start_position(ctx))

        ctx["used_start_positions"].clear()
        ctx.setdefault("tried_this_group", set()).add(key)
        self.assertIsNone(utils.sample_start_position(ctx))


if __name__ == "__main__":
    unittest.main()
