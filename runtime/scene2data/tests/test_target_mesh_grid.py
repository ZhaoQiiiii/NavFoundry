"""GLB 内存占据栅格：保守表面体素化、球形膨胀与全局格线对齐。"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
MESH_GRID = REPO_ROOT / "runtime/scene2data/tools/targets_generator/mesh_grid.py"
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


if __name__ == "__main__":
    unittest.main()
