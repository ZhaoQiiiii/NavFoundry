"""目标点安全掩码、扰动区域与 6 邻域可达性查询。"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
UTILS = REPO_ROOT / "runtime/scene2data/tools/targets_generator/utils.py"
MESH_GRID = REPO_ROOT / "runtime/scene2data/tools/targets_generator/mesh_grid.py"
RESOLUTION = 0.1


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


utils = load_module(UTILS, "target_utils_under_test")
mesh_grid = load_module(MESH_GRID, "target_mesh_grid_for_reachability")


def make_ctx(occ_inflated, origin=(0.0, 0.0, 0.0), resolution=RESOLUTION):
    occ_inflated = np.asarray(occ_inflated, dtype=bool)
    return {
        "occ": occ_inflated.copy(),
        "occ_inflated": occ_inflated,
        "origin": np.asarray(origin, dtype=np.float64),
        "resolution": resolution,
        "dims": occ_inflated.shape,
    }


def inflated_ctx(raw_occ, origin=(0.0, 0.0, 0.0), steps=3):
    return make_ctx(mesh_grid.inflate_obstacles(raw_occ, steps=steps), origin=origin)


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

        # 两个 5x5 自由块只在角点 (6,6)/(7,7) 对角接触
        free = {(x, y) for x in range(2, 7) for y in range(2, 7)} | {
            (x, y) for x in range(7, 12) for y in range(7, 12)
        }

        def chebyshev(point, other):
            return max(abs(point[0] - other[0]), abs(point[1] - other[1]))

        pattern = np.array(
            [
                [min(chebyshev((x, y), p) for p in free) >= 2 for y in range(14)]
                for x in range(14)
            ],
            dtype=bool,
        )
        occ_inflated = np.zeros((14, 14, 31), dtype=bool)
        occ_inflated[:, :, 0] = True
        occ_inflated[:, :, 1:] = pattern[:, :, None]
        ctx = make_ctx(occ_inflated)
        utils.prepare_navigation_space(ctx)

        u_world = [0.45, 0.45, 1.05]  # 体素 (4,4,10)，zone == A
        v_world = [0.95, 0.95, 1.05]  # 体素 (9,9,10)，zone == B
        self.assertTrue(utils.is_disturb_zone_safe(u_world, [0.2, 0.2, 0.0], ctx))
        self.assertTrue(utils.is_disturb_zone_safe(v_world, [0.2, 0.2, 0.0], ctx))
        self.assertEqual(int(ctx["component_labels"][4, 4, 10]), 1)
        self.assertEqual(int(ctx["component_labels"][9, 9, 10]), 2)
        self.assertFalse(utils.are_points_connected(u_world, v_world, ctx))

        # 26 邻域对照：证明该用例区分的是 6/26 连通，而不是扰动区域不安全
        labels26 = ndimage.label(
            ctx["safe_mask"], structure=ndimage.generate_binary_structure(3, 3)
        )[0]
        ctx26 = dict(ctx, component_labels=labels26)
        self.assertEqual(int(labels26[4, 4, 10]), int(labels26[9, 9, 10]))
        self.assertTrue(utils.are_points_connected(u_world, v_world, ctx26))

    def test_route_above_target_height_range_is_allowed(self):
        raw = np.zeros((61, 61, 61), dtype=bool)
        raw[:, :, 0] = True
        raw[30, :, 1:26] = True
        ctx = inflated_ctx(raw)
        utils.prepare_navigation_space(ctx)
        left = [1.05, 3.05, 1.55]
        right = [5.05, 3.05, 1.55]
        self.assertTrue(utils.are_points_connected(left, right, ctx))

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
        self.assertTrue(utils.is_point_safe(pos, ctx))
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
        cls.ctx = inflated_ctx(raw, origin=(0.0, 0.0, -2.0))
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


if __name__ == "__main__":
    unittest.main()
