"""GLB 内存占据栅格：保守表面体素化、球形膨胀与全局格线对齐。"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
MESH_GRID = REPO_ROOT / "pipelines/scene2data/tools/targets_generator/mesh_grid.py"
RESOLUTION = 0.1


def load_mesh_grid_module():
    spec = importlib.util.spec_from_file_location("mesh_grid_under_test", MESH_GRID)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_glb(path, meshes):
    """meshes: list of (trimesh.Trimesh, 4x4 transform or None)。"""
    scene = trimesh.Scene()
    for index, (mesh, transform) in enumerate(meshes):
        scene.add_geometry(
            mesh,
            node_name=f"node{index}",
            geom_name=f"geom{index}",
            transform=transform,
        )
    scene.export(str(path))


def quad(corners):
    vertices = np.asarray(corners, dtype=np.float64)
    return trimesh.Trimesh(
        vertices=vertices,
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )


def occupied_global_indices(occ, origin, resolution=RESOLUTION):
    origin_idx = np.rint(np.asarray(origin, dtype=np.float64) / resolution).astype(np.int64)
    return {tuple(row) for row in (np.argwhere(occ) + origin_idx)}


def quads_mesh(quads):
    """把一组四边形拼成世界帧 mesh；顶点不合并，保留真实三角形。"""
    vertices = []
    faces = []
    for corners in quads:
        base = len(vertices)
        vertices.extend(corners)
        faces.append([base, base + 1, base + 2])
        faces.append([base, base + 2, base + 3])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def floor_quad(x0, x1, y0, y1, z=0.0):
    return [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]


def wall_x_quad(x, y0, y1, z0, z1):
    """法线沿 X 的竖直墙面（世界坐标）。"""
    return [[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]]


def wall_y_quad(y, x0, x1, z0, z1):
    """法线沿 Y 的竖直墙面（世界坐标）。"""
    return [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]


def closed_room_quads(half=2.0, height=3.0, floor=True, ceiling=False,
                      floor_quads=None, east_quads=None):
    """四面墙围合的房间；可替换地板与东墙以构造开口/缺角。"""
    quads = []
    if floor:
        quads.append(floor_quad(-half, half, -half, half))
    if floor_quads:
        quads.extend(floor_quads)
    if ceiling:
        quads.append(floor_quad(-half, half, -half, half, z=height))
    quads.append(wall_y_quad(-half, -half, half, 0.0, height))
    quads.append(wall_y_quad(half, -half, half, 0.0, height))
    quads.append(wall_x_quad(-half, -half, half, 0.0, height))
    if east_quads is None:
        quads.append(wall_x_quad(half, -half, half, 0.0, height))
    else:
        quads.extend(east_quads)
    return quads


def wall_x_with_door(x, y0, y1, z0, z1, door_y0, door_y1, door_top):
    """X 向墙面，门洞覆盖 [door_y0, door_y1] 且从 z0 到 door_top。"""
    quads = [
        wall_x_quad(x, y0, door_y0, z0, z1),
        wall_x_quad(x, door_y1, y1, z0, z1),
    ]
    if door_top < z1:
        quads.append(wall_x_quad(x, door_y0, door_y1, door_top, z1))
    return quads


def floor_with_hole_quads(x0, x1, y0, y1, hx0, hx1, hy0, hy1, z=0.0):
    """矩形地板挖去一个矩形孔，返回孔四周的地板四边形。"""
    return [
        floor_quad(x0, hx0, y0, y1, z=z),
        floor_quad(hx1, x1, y0, y1, z=z),
        floor_quad(hx0, hx1, y0, hy0, z=z),
        floor_quad(hx0, hx1, hy1, y1, z=z),
    ]


def translated_quads(quads, dx, dy=0.0):
    return [[[x + dx, y + dy, z] for x, y, z in corners] for corners in quads]


class MeshGridLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_grid_module()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def write_scene(self, name, glb_source=None, glb_bytes=None):
        scene = self.root / name
        output = scene / "output"
        output.mkdir(parents=True)
        if glb_source is not None:
            (output / "3dgs.collision.glb").write_bytes(Path(glb_source).read_bytes())
        if glb_bytes is not None:
            (output / "3dgs.collision.glb").write_bytes(glb_bytes)
        # 旧地图文件即便损坏也不应被读取
        (output / "3dgs.occ").write_bytes(b"garbage-occ")
        (output / "3dgs_inflated.occ").write_bytes(b"garbage-occ")
        (output / "mesh_surface.pcd").write_bytes(b"garbage-pcd")
        (output / "3dgs.pcd").write_bytes(b"garbage-pcd")
        return scene

    def test_load_mesh_grid_reads_only_collision_glb(self):
        square = quad(
            [
                [0.55, 0.55, 0.25],
                [0.75, 0.55, 0.25],
                [0.75, 0.75, 0.25],
                [0.55, 0.75, 0.25],
            ]
        )
        glb = self.root / "plain.glb"
        write_glb(glb, [(square, None)])
        scene = self.write_scene("scene_glb_only", glb_source=glb)

        ctx = self.module.load_mesh_grid(str(scene))

        self.assertEqual(ctx["resolution"], RESOLUTION)
        self.assertEqual(ctx["dims"], ctx["occ"].shape)
        self.assertEqual(ctx["occ"].dtype, bool)
        self.assertEqual(ctx["occ_inflated"].dtype, bool)
        self.assertEqual(ctx["occ"].shape, ctx["occ_inflated"].shape)
        origin = np.asarray(ctx["origin"], dtype=np.float64)
        self.assertTrue(np.allclose(origin / RESOLUTION, np.rint(origin / RESOLUTION), atol=1e-9))
        self.assertFalse(np.any(ctx["occ"] & ~ctx["occ_inflated"]))

        expected = {(-ix, -iy, 2) for ix in (6, 7, 8) for iy in (6, 7, 8)}
        self.assertEqual(occupied_global_indices(ctx["occ"], ctx["origin"]), expected)
        self.assertGreaterEqual(int(np.count_nonzero(ctx["occ_inflated"])), int(np.count_nonzero(ctx["occ"])))

    def test_load_mesh_grid_requires_glb(self):
        scene = self.write_scene("scene_missing_glb")
        with self.assertRaises(FileNotFoundError):
            self.module.load_mesh_grid(str(scene))

    def test_load_mesh_grid_rejects_corrupt_glb(self):
        scene = self.write_scene("scene_corrupt_glb", glb_bytes=b"not a glb")
        with self.assertRaises(ValueError):
            self.module.load_mesh_grid(str(scene))

    def test_load_mesh_grid_rejects_scene_without_faces(self):
        empty = trimesh.Trimesh(vertices=[[0.0, 0.0, 0.0]], faces=[], process=False)
        glb = self.root / "empty.glb"
        write_glb(glb, [(empty, None)])
        scene = self.write_scene("scene_empty_glb", glb_source=glb)
        with self.assertRaises(ValueError):
            self.module.load_mesh_grid(str(scene))


class MultiInstanceAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_grid_module()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_node_transforms_and_xy_flip_land_negative_voxels(self):
        first = quad(
            [
                [0.55, 0.55, 0.25],
                [0.75, 0.55, 0.25],
                [0.75, 0.75, 0.25],
                [0.55, 0.75, 0.25],
            ]
        )
        second = quad(
            [
                [0.55, 0.55, 0.25],
                [0.75, 0.55, 0.25],
                [0.75, 0.75, 0.25],
                [0.55, 0.75, 0.25],
            ]
        )
        transform = trimesh.transformations.translation_matrix([2.0, -1.0, 0.0])
        glb = self.root / "multi_instance.glb"
        write_glb(glb, [(first, None), (second, transform)])
        scene = self.root / "scene"
        output = scene / "output"
        output.mkdir(parents=True)
        (output / "3dgs.collision.glb").write_bytes(glb.read_bytes())

        ctx = self.module.load_mesh_grid(str(scene))

        # 第一个实例在翻转后落入 x,y = -0.75..-0.55 的负坐标体素
        flipped = {(-ix, -iy, 2) for ix in (6, 7, 8) for iy in (6, 7, 8)}
        # 第二个实例先平移 (2, -1)，再随世界帧翻转
        translated = {(-ix, iy, 2) for ix in (26, 27, 28) for iy in (2, 3, 4)}
        self.assertEqual(occupied_global_indices(ctx["occ"], ctx["origin"]), flipped | translated)


class SurfaceVoxelizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_grid_module()

    def test_axis_aligned_plane_covers_every_intersecting_voxel(self):
        plane = quad(
            [
                [0.05, 0.05, 0.25],
                [0.85, 0.05, 0.25],
                [0.85, 0.85, 0.25],
                [0.05, 0.85, 0.25],
            ]
        )
        occ, origin = self.module.voxelize_surface(plane, RESOLUTION)
        expected = {(ix, iy, 2) for ix in range(9) for iy in range(9)}
        self.assertEqual(occupied_global_indices(occ, origin), expected)

    def test_boundary_contact_marks_voxels_on_both_sides(self):
        plane = quad(
            [
                [0.05, 0.05, 0.5],
                [0.85, 0.05, 0.5],
                [0.85, 0.85, 0.5],
                [0.05, 0.85, 0.5],
            ]
        )
        occ, origin = self.module.voxelize_surface(plane, RESOLUTION)
        expected = {(ix, iy, iz) for ix in range(9) for iy in range(9) for iz in (4, 5)}
        self.assertEqual(occupied_global_indices(occ, origin), expected)

    def test_slanted_plane_covers_every_definitely_intersecting_voxel(self):
        plane = quad(
            [
                [-2.0, -2.0, 0.6],
                [2.0, -2.0, 1.0],
                [2.0, 2.0, 1.4],
                [-2.0, 2.0, 1.0],
            ]
        )
        occ, origin = self.module.voxelize_surface(plane, RESOLUTION)
        origin = np.asarray(origin, dtype=np.float64)

        checked = 0
        for local in np.ndindex(occ.shape):
            ix, iy, iz = local
            x0 = origin[0] + ix * RESOLUTION
            y0 = origin[1] + iy * RESOLUTION
            z0 = origin[2] + iz * RESOLUTION
            x1, y1, z1 = x0 + RESOLUTION, y0 + RESOLUTION, z0 + RESOLUTION
            # 只检查完整落在三角形覆盖范围内的体素，避免边界归属歧义
            if not (x0 >= -1.5 and x1 <= 1.5 and y0 >= -1.5 and y1 <= 1.5):
                continue
            f_min = 1.0 + 0.1 * (x0 + y0)
            f_max = 1.0 + 0.1 * (x1 + y1)
            margin = 0.003
            if f_max < z0 - margin or f_min > z1 + margin:
                self.assertFalse(occ[local], f"未相交体素被标记: {local}")
            elif f_min > z0 + margin and f_max < z1 - margin:
                self.assertTrue(occ[local], f"相交体素未被标记: {local}")
            else:
                continue
            checked += 1
        self.assertGreater(checked, 0)

    def test_degenerate_faces_are_skipped(self):
        mesh = trimesh.Trimesh(
            vertices=[
                [0.05, 0.05, 0.25],
                [0.85, 0.05, 0.25],
                [0.85, 0.85, 0.25],
                [0.05, 0.85, 0.25],
                [0.3, 0.3, 0.25],
                [0.6, 0.6, 0.25],
                [0.9, 0.9, 0.25],
            ],
            faces=[[0, 1, 2], [0, 2, 3], [4, 5, 6]],
            process=False,
        )
        occ, origin = self.module.voxelize_surface(mesh, RESOLUTION)
        expected = {(ix, iy, 2) for ix in range(9) for iy in range(9)}
        self.assertEqual(occupied_global_indices(occ, origin), expected)

    def test_all_degenerate_faces_fail_explicitly(self):
        mesh = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        with self.assertRaises(ValueError):
            self.module.voxelize_surface(mesh, RESOLUTION)

    def test_invalid_resolution_is_rejected(self):
        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
        for resolution in (0.0, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                self.module.voxelize_surface(mesh, resolution)


class InflationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_grid_module()

    def single_voxel(self, shape=11, center=5):
        occ = np.zeros((shape, shape, shape), dtype=bool)
        occ[center, center, center] = True
        return occ

    def test_spherical_kernel_for_production_steps(self):
        occ = self.single_voxel()
        inflated = self.module.inflate_obstacles(occ, steps=3)

        self.assertEqual(inflated.shape, occ.shape)
        self.assertEqual(inflated.dtype, bool)
        self.assertTrue(inflated[8, 5, 5])  # (3,0,0) -> 9
        self.assertTrue(inflated[7, 7, 6])  # (2,2,1) -> 9
        self.assertFalse(inflated[7, 7, 7])  # (2,2,2) -> 12
        self.assertFalse(inflated[8, 7, 7])  # (3,2,2) -> 17
        self.assertTrue(occ[5, 5, 5])
        self.assertEqual(int(np.count_nonzero(occ)), 1)

    def test_steps_one_keeps_full_26_neighborhood(self):
        occ = self.single_voxel()
        inflated = self.module.inflate_obstacles(occ, steps=1)

        self.assertTrue(inflated[6, 6, 6])
        self.assertTrue(inflated[6, 5, 5])
        self.assertFalse(inflated[7, 5, 5])

    def test_closed_room_center_is_not_filled(self):
        room = trimesh.creation.box(extents=[4.0, 4.0, 2.0])
        mesh_grid = load_mesh_grid_module()
        occ, origin = mesh_grid.voxelize_surface(room, RESOLUTION)

        origin_idx = np.rint(np.asarray(origin) / RESOLUTION).astype(np.int64)
        center = tuple(int(v) for v in (-origin_idx))
        self.assertFalse(occ[center], "封闭房间中心不应被表面体素化填满")
        self.assertTrue(np.any(occ), "房间墙体表面应被标记")


class NavigationDomainTests(unittest.TestCase):
    """由真实三角形推断保守导航域：围合、地板层与开口。"""

    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_grid_module()

    def domain_for_mesh(self, mesh, height_range=(1.0, 2.0), max_support_gap=3.0):
        occ, origin = self.module.voxelize_surface(mesh, RESOLUTION)
        domain = self.module.build_navigation_domain(
            mesh,
            origin,
            occ.shape,
            RESOLUTION,
            height_range=height_range,
            max_support_gap=max_support_gap,
        )
        return domain, origin

    def domain_for_quads(self, quads, **kwargs):
        return self.domain_for_mesh(quads_mesh(quads), **kwargs)

    def index_of(self, point, origin):
        origin_idx = np.rint(np.asarray(origin) / RESOLUTION).astype(np.int64)
        return tuple(
            int(np.floor(value / RESOLUTION)) - int(offset)
            for value, offset in zip(point, origin_idx)
        )

    def navigation_at(self, domain, origin, point):
        return bool(domain["navigation_mask"][self.index_of(point, origin)])

    def assert_navigation(self, domain, origin, point, expected):
        self.assertEqual(
            self.navigation_at(domain, origin, point),
            expected,
            f"point={point} index={self.index_of(point, origin)}",
        )

    # ---- Step 1: 围合与地板覆盖 ----

    def test_closed_room_center_is_navigable(self):
        domain, origin = self.domain_for_quads(closed_room_quads())
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)
        self.assertEqual(
            domain["boundary_stats"]["domain_source"], "dominant_floor_coverage"
        )
        self.assertEqual(domain["boundary_stats"]["floor_layer"], 0)
        self.assertAlmostEqual(domain["boundary_stats"]["floor_height"], 0.0)
        self.assertEqual(domain["boundary_stats"]["domain_components"], 1)
        self.assertGreater(domain["boundary_stats"]["floor_patches"], 0)
        self.assertGreater(domain["boundary_stats"]["navigation_voxels"], 0)

    def test_floor_extension_is_limited_to_support_coverage(self):
        quads = closed_room_quads(floor_quads=[floor_quad(2.0, 3.5, -2.0, 2.0)])
        domain, origin = self.domain_for_quads(quads)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)
        # 方案 A：同一支撑层连续重建的墙外地面也在候选范围内
        self.assert_navigation(domain, origin, (2.6, 0.0, 1.5), True)
        # 覆盖终止之外仍拒绝
        self.assert_navigation(domain, origin, (4.0, 0.0, 1.5), False)

    def test_l_shaped_missing_floor_corner_is_rejected(self):
        l_floor = [floor_quad(-2.0, 2.0, -2.0, 0.0), floor_quad(-2.0, 0.0, 0.0, 2.0)]
        quads = closed_room_quads(floor=False, floor_quads=l_floor)
        domain, origin = self.domain_for_quads(quads)
        self.assert_navigation(domain, origin, (-1.0, -1.0, 1.5), True)
        self.assert_navigation(domain, origin, (1.0, 1.0, 1.5), False)

    def test_floor_hole_with_table_above_is_rejected(self):
        hole_floor = floor_with_hole_quads(-2.0, 2.0, -2.0, 2.0, -0.3, 0.3, -0.3, 0.3)
        table = floor_quad(-0.6, 0.6, -0.6, 0.6, z=0.7)
        quads = closed_room_quads(floor=False, floor_quads=hole_floor) + [table]
        domain, origin = self.domain_for_quads(quads)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), False)
        self.assert_navigation(domain, origin, (1.0, 1.0, 1.5), True)

        table_k = self.index_of((0.0, 0.0, 0.7), origin)[2]
        self.assertFalse(domain["floor_mask"][:, :, table_k].any())

    def test_table_and_ceiling_do_not_change_floor_layer(self):
        table = floor_quad(-0.6, 0.6, -0.6, 0.6, z=0.7)
        quads = closed_room_quads(ceiling=True, floor_quads=[table])
        domain, origin = self.domain_for_quads(quads)

        floor_k = self.index_of((1.0, 1.0, 0.0), origin)[2]
        table_k = self.index_of((0.0, 0.0, 0.7), origin)[2]
        ceiling_k = self.index_of((0.0, 0.0, 3.0), origin)[2]
        self.assertTrue(domain["floor_mask"][:, :, floor_k].any())
        self.assertFalse(domain["floor_mask"][:, :, table_k].any())
        self.assertFalse(domain["floor_mask"][:, :, ceiling_k].any())
        self.assert_navigation(domain, origin, (1.0, 1.0, 1.5), True)

    # ---- Step 4: 开口与异常几何 ----

    def test_open_exterior_door_preserves_support_domain(self):
        east = wall_x_with_door(
            2.0, -2.0, 2.0, 0.0, 3.0, door_y0=-0.5, door_y1=0.5, door_top=2.5
        )
        domain, origin = self.domain_for_quads(closed_room_quads(east_quads=east))
        self.assertEqual(
            domain["boundary_stats"]["domain_source"], "dominant_floor_coverage"
        )
        self.assertGreater(domain["boundary_stats"]["navigation_voxels"], 0)
        self.assertIsNone(domain["boundary_stats"]["empty_reason"])
        self.assertNotIn("enclosed_regions", domain["boundary_stats"])
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)

    def test_missing_wall_preserves_support_domain(self):
        domain, origin = self.domain_for_quads(closed_room_quads(east_quads=[]))
        self.assertGreater(domain["boundary_stats"]["navigation_voxels"], 0)
        self.assertEqual(domain["boundary_stats"]["floor_layer"], 0)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)

    def test_diagonal_gap_does_not_remove_support_domain(self):
        # 墙体裂缝保持原样；方案 A 不自动补墙，地板支撑域也不因裂缝消失。
        quads = [
            floor_quad(-2.0, 2.0, -2.0, 2.0),
            wall_y_quad(-2.02, -2.05, 2.10, 0.0, 3.0),
            wall_y_quad(2.02, -2.05, 2.20, 0.0, 3.0),
            wall_x_quad(-2.02, -2.02, 2.02, 0.0, 3.0),
            wall_x_quad(2.05, -2.02, 0.96, 0.0, 3.0),
            wall_x_quad(2.15, 1.04, 2.02, 0.0, 3.0),
        ]
        domain, origin = self.domain_for_quads(quads)
        self.assertNotIn("enclosed_regions", domain["boundary_stats"])
        self.assertGreater(domain["boundary_stats"]["navigation_voxels"], 0)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)

    def test_internal_door_preserves_domain(self):
        internal_wall = [
            wall_x_quad(0.0, -2.0, -0.4, 0.0, 3.0),
            wall_x_quad(0.0, 0.4, 2.0, 0.0, 3.0),
            wall_x_quad(0.0, -0.4, 0.4, 2.5, 3.0),
        ]
        domain, origin = self.domain_for_quads(closed_room_quads() + internal_wall)
        self.assertEqual(domain["boundary_stats"]["domain_components"], 1)
        self.assert_navigation(domain, origin, (-1.0, 0.0, 1.5), True)
        self.assert_navigation(domain, origin, (1.0, 0.0, 1.5), True)

    def test_reversed_winding_preserves_domain(self):
        mesh = quads_mesh(closed_room_quads())
        reversed_mesh = trimesh.Trimesh(
            vertices=np.array(mesh.vertices),
            faces=np.array(mesh.faces)[:, [0, 2, 1]],
            process=False,
        )
        domain, origin = self.domain_for_mesh(reversed_mesh)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)

    def test_degenerate_faces_do_not_change_domain(self):
        base_mesh = quads_mesh(closed_room_quads())
        base_domain, base_origin = self.domain_for_mesh(base_mesh)

        vertices = np.vstack(
            [np.array(base_mesh.vertices), [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]]]
        )
        faces = np.vstack([np.array(base_mesh.faces), [[len(base_mesh.vertices),
                                                        len(base_mesh.vertices) + 1,
                                                        len(base_mesh.vertices) + 2]]])
        degenerate_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        domain, origin = self.domain_for_mesh(degenerate_mesh)

        self.assertTrue(np.allclose(base_origin, origin))
        self.assertTrue(np.array_equal(base_domain["floor_mask"], domain["floor_mask"]))
        self.assertTrue(
            np.array_equal(base_domain["navigation_mask"], domain["navigation_mask"])
        )

    def test_room_without_ceiling_preserves_domain(self):
        domain, origin = self.domain_for_quads(closed_room_quads(ceiling=False))
        self.assertEqual(domain["boundary_stats"]["domain_components"], 1)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)

    def test_two_separate_rooms_preserve_domain(self):
        left = translated_quads(closed_room_quads(half=1.0), dx=-3.0)
        right = translated_quads(closed_room_quads(half=1.0), dx=3.0)
        domain, origin = self.domain_for_quads(left + right)
        self.assertEqual(domain["boundary_stats"]["domain_components"], 2)
        self.assert_navigation(domain, origin, (-3.0, 0.0, 1.5), True)
        self.assert_navigation(domain, origin, (3.0, 0.0, 1.5), True)


class FloorCoverageDomainTests(unittest.TestCase):
    """候选方案 A：主导支撑层几何覆盖，不依赖墙体围合。"""

    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_grid_module()

    def domain_for_mesh(self, mesh, height_range=(1.0, 2.0), max_support_gap=3.0):
        occ, origin = self.module.voxelize_surface(mesh, RESOLUTION)
        domain = self.module.build_floor_coverage_domain(
            mesh,
            origin,
            occ.shape,
            RESOLUTION,
            height_range=height_range,
            max_support_gap=max_support_gap,
        )
        return domain, origin

    def domain_for_quads(self, quads, **kwargs):
        # 纯地板 mesh 的 Z 上界不足以容纳 3 m 导航域；补一段远处高墙撑开栅格。
        extent = wall_x_quad(10.0, -1.0, 1.0, 0.0, 3.0)
        return self.domain_for_mesh(quads_mesh(quads + [extent]), **kwargs)

    def index_of(self, point, origin):
        origin_idx = np.rint(np.asarray(origin) / RESOLUTION).astype(np.int64)
        return tuple(
            int(np.floor(value / RESOLUTION)) - int(offset)
            for value, offset in zip(point, origin_idx)
        )

    def navigation_at(self, domain, origin, point):
        return bool(domain["navigation_mask"][self.index_of(point, origin)])

    def assert_navigation(self, domain, origin, point, expected):
        self.assertEqual(
            self.navigation_at(domain, origin, point),
            expected,
            f"point={point} index={self.index_of(point, origin)}",
        )

    def test_floor_domain_survives_open_wall(self):
        domain, origin = self.domain_for_quads(closed_room_quads(east_quads=[]))
        self.assertTrue(domain["navigation_mask"].any())
        self.assertEqual(
            domain["boundary_stats"]["domain_source"], "dominant_floor_coverage"
        )
        self.assertIsNone(domain["boundary_stats"]["empty_reason"])
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)

    def test_dominant_floor_beats_low_sliver(self):
        quads = [
            floor_quad(-2.0, 2.0, -2.0, 2.0, z=0.0),
            floor_quad(3.0, 4.5, -0.75, 0.75, z=-0.3),
        ]
        domain, origin = self.domain_for_quads(quads)
        self.assertEqual(domain["boundary_stats"]["floor_layer"], 0)
        self.assertAlmostEqual(domain["boundary_stats"]["floor_height"], 0.0)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)
        self.assert_navigation(domain, origin, (3.75, 0.0, 1.5), False)

    def test_upper_table_does_not_fill_floor_hole(self):
        hole_floor = floor_with_hole_quads(-2.0, 2.0, -2.0, 2.0, -0.3, 0.3, -0.3, 0.3)
        table = floor_quad(-0.6, 0.6, -0.6, 0.6, z=0.7)
        domain, origin = self.domain_for_quads(hole_floor + [table])
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), False)
        self.assert_navigation(domain, origin, (1.0, 1.0, 1.5), True)

        table_k = self.index_of((0.0, 0.0, 0.7), origin)[2]
        self.assertFalse(domain["floor_mask"][:, :, table_k].any())

    def test_unreachable_lower_floor_is_not_selected(self):
        quads = [
            floor_quad(-2.0, 2.0, -2.0, 2.0, z=0.0),
            floor_quad(3.0, 9.0, -3.0, 3.0, z=-4.4),
        ]
        domain, origin = self.domain_for_quads(quads)
        self.assertEqual(domain["boundary_stats"]["floor_layer"], 0)
        self.assertAlmostEqual(domain["boundary_stats"]["floor_height"], 0.0)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)
        self.assert_navigation(domain, origin, (6.0, 0.0, 1.5), False)

    def test_equal_floor_scores_choose_lower_layer(self):
        quads = [
            floor_quad(-1.0, 1.0, -1.0, 1.0, z=0.0),
            floor_quad(-1.0, 1.0, -1.0, 1.0, z=0.5),
        ]
        domain, origin = self.domain_for_quads(quads)
        self.assertEqual(domain["boundary_stats"]["floor_layer"], 0)
        self.assertAlmostEqual(domain["boundary_stats"]["floor_height"], 0.0)

        lower_k = self.index_of((0.0, 0.0, 0.0), origin)[2]
        upper_k = self.index_of((0.0, 0.0, 0.5), origin)[2]
        self.assertTrue(domain["floor_mask"][:, :, lower_k].any())
        self.assertFalse(domain["floor_mask"][:, :, upper_k].any())

    def test_l_shaped_floor_keeps_missing_corner_uncovered(self):
        quads = [
            floor_quad(-2.0, 2.0, -2.0, 0.0),
            floor_quad(-2.0, 0.0, 0.0, 2.0),
        ]
        domain, origin = self.domain_for_quads(quads)
        self.assert_navigation(domain, origin, (-1.0, -1.0, 1.5), True)
        self.assert_navigation(domain, origin, (-1.0, 1.0, 1.5), True)
        self.assert_navigation(domain, origin, (1.0, 1.0, 1.5), False)

    def test_reversed_winding_preserves_floor_coverage(self):
        mesh = quads_mesh(
            [
                floor_quad(-2.0, 2.0, -2.0, 2.0),
                wall_x_quad(10.0, -1.0, 1.0, 0.0, 3.0),
            ]
        )
        reversed_mesh = trimesh.Trimesh(
            vertices=np.array(mesh.vertices),
            faces=np.array(mesh.faces)[:, [0, 2, 1]],
            process=False,
        )
        domain, origin = self.domain_for_mesh(reversed_mesh)
        self.assert_navigation(domain, origin, (0.0, 0.0, 1.5), True)

    def test_negative_coordinates_are_supported(self):
        domain, origin = self.domain_for_quads(
            [floor_quad(-6.0, -2.0, -6.0, -2.0)]
        )
        self.assert_navigation(domain, origin, (-4.0, -4.0, 1.5), True)

    def test_vertical_only_mesh_reports_empty_floor_reason(self):
        domain, origin = self.domain_for_quads(
            [wall_x_quad(0.0, -1.0, 1.0, 0.0, 3.0)]
        )
        self.assertFalse(domain["navigation_mask"].any())
        self.assertFalse(domain["floor_mask"].any())
        self.assertIsNotNone(domain["boundary_stats"]["empty_reason"])
        self.assertIsNone(domain["boundary_stats"]["floor_layer"])
        self.assertIsNone(domain["boundary_stats"]["floor_height"])


class NavigationDomainLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_grid_module()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_load_mesh_grid_exposes_navigation_domain_fields(self):
        mesh = quads_mesh(closed_room_quads())
        glb = self.root / "room.glb"
        write_glb(glb, [(mesh, None)])
        scene = self.root / "scene_room"
        output = scene / "output"
        output.mkdir(parents=True)
        (output / "3dgs.collision.glb").write_bytes(glb.read_bytes())

        ctx = self.module.load_mesh_grid(
            str(scene), height_range=(1.2, 1.8), max_support_gap=2.5
        )

        for key in ("floor_mask", "navigation_mask", "boundary_stats"):
            self.assertIn(key, ctx)
        self.assertEqual(ctx["navigation_mask"].shape, ctx["dims"])
        self.assertEqual(ctx["floor_mask"].shape, ctx["dims"])

        origin_idx = np.rint(np.asarray(ctx["origin"]) / RESOLUTION).astype(np.int64)
        index = tuple(
            int(np.floor(value / RESOLUTION)) - int(offset)
            for value, offset in zip((0.0, 0.0, 1.5), origin_idx)
        )
        self.assertTrue(ctx["navigation_mask"][index])


if __name__ == "__main__":
    unittest.main()
