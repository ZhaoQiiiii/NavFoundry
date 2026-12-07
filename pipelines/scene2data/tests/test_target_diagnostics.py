"""诊断工具回归：距离变换、全高度水平层与 ROI 实际相交取样。"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = REPO_ROOT / "pipelines/scene2data/tools/targets_generator"

sys.path.insert(0, str(TOOL_DIR))
import diagnose  # noqa: E402
import utils  # noqa: E402


def quads_mesh(quads):
    vertices = []
    faces = []
    for corners in quads:
        base = len(vertices)
        vertices.extend(corners)
        faces.append([base, base + 1, base + 2])
        faces.append([base, base + 2, base + 3])
    return trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64), faces=faces, process=False
    )


def triangle_mesh(vertices):
    return trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=[[0, 1, 2]],
        process=False,
    )


class ThickestNavigationPointTest(unittest.TestCase):
    def test_thickest_point_uses_inside_distance(self):
        mask = np.zeros((12, 12, 6), dtype=bool)
        mask[1:5, 1:5, 1:5] = True  # 4x4x4 厚块
        mask[8:11, 8:9, 1:5] = True  # 3x1x4 薄条

        point = diagnose.thickest_navigation_point(
            mask, [0.0, 0.0, 0.0], 0.1, (0.0, 0.6)
        )

        self.assertIsNotNone(point)
        grid_ctx = {"origin": [0.0, 0.0, 0.0], "resolution": 0.1, "dims": mask.shape}
        index = utils.world_to_grid(point, grid_ctx)
        self.assertIsNotNone(index[0])
        self.assertTrue(
            1 <= index[0] < 5 and 1 <= index[1] < 5 and 1 <= index[2] < 5,
            f"所选点 {index} 不在 4x4x4 厚块内",
        )

    def test_empty_mask_returns_none(self):
        empty = np.zeros((5, 5, 5), dtype=bool)
        self.assertIsNone(
            diagnose.thickest_navigation_point(
                empty, [0.0, 0.0, 0.0], 0.1, (1.0, 2.0)
            )
        )


class HorizontalSurfaceLayersTest(unittest.TestCase):
    def test_surface_stats_include_upper_layers(self):
        lower = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]]
        upper = [[0.0, 0.0, 3.0], [2.0, 0.0, 3.0], [2.0, 2.0, 3.0], [0.0, 2.0, 3.0]]
        mesh = quads_mesh([lower, upper])

        layers = diagnose.horizontal_surface_layers(mesh, 0.1)

        by_z = {round(item["z_lower"], 6): item for item in layers}
        self.assertIn(0.0, by_z)
        self.assertIn(3.0, by_z)
        self.assertEqual(by_z[0.0]["triangle_count"], 2)
        self.assertEqual(by_z[3.0]["triangle_count"], 2)
        self.assertAlmostEqual(by_z[0.0]["surface_area_m2"], 4.0)
        self.assertAlmostEqual(by_z[3.0]["surface_area_m2"], 4.0)


class ProbeGeometryTest(unittest.TestCase):
    def test_exit_probe_uses_requested_location(self):
        wall = [
            [0.25, -1.0, 0.0],
            [0.25, 1.0, 0.0],
            [0.25, 1.0, 3.0],
            [0.25, -1.0, 3.0],
        ]
        floor = [
            [4.5, -0.5, 0.0],
            [5.5, -0.5, 0.0],
            [5.5, 0.5, 0.0],
            [4.5, 0.5, 0.0],
        ]
        mesh = quads_mesh([wall, floor])

        first = diagnose.probe_geometry(mesh, (0.0, 0.0), 0.5, (1.0, 2.0))
        second = diagnose.probe_geometry(mesh, (5.0, 0.0), 0.5, (1.0, 2.0))

        self.assertEqual(first["roi_xy"], [0.0, 0.0])
        self.assertEqual(second["roi_xy"], [5.0, 0.0])
        self.assertGreater(first["vertical"]["count"], 0)
        self.assertEqual(first["horizontal"]["count"], 0)
        self.assertGreater(second["horizontal"]["count"], 0)
        self.assertEqual(second["vertical"]["count"], 0)

    def test_triangle_crossing_roi_is_included_despite_centroid(self):
        mesh = triangle_mesh(
            [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 0.0]]
        )
        centroid = mesh.triangles.mean(axis=1)[0]
        self.assertGreater(abs(centroid[1]), 0.5)  # 质心在 ROI 外

        result = diagnose.probe_geometry(mesh, (0.0, 0.0), 0.5, (1.0, 2.0))

        self.assertEqual(result["triangle_count"], 1)
        self.assertEqual(result["horizontal"]["count"], 1)
        self.assertEqual(result["horizontal"]["below_band"], 1)


class VerifyCandidateTasksTest(unittest.TestCase):
    def make_grid_ctx(self):
        dims = (80, 80, 40)
        resolution = 0.1
        origin = np.zeros(3)
        floor_mask = np.zeros(dims, dtype=bool)
        navigation_mask = np.zeros(dims, dtype=bool)
        floor_mask[5:65, 5:65, 10] = True
        navigation_mask[5:65, 5:65, 10:40] = True
        ctx = {
            "occ": np.zeros(dims, dtype=bool),
            "occ_inflated": np.zeros(dims, dtype=bool),
            "origin": origin,
            "resolution": resolution,
            "dims": dims,
            "floor_mask": floor_mask,
            "navigation_mask": navigation_mask,
        }
        utils.prepare_navigation_space(ctx)
        return ctx

    def test_verify_candidate_tasks_isolates_seeds_and_outputs(self):
        ctx = self.make_grid_ctx()
        with tempfile.TemporaryDirectory() as tmp:
            result = diagnose.verify_candidate_tasks(
                ctx, tmp, seeds=(0, 1), deadline_seconds=10
            )

            self.assertEqual(result["successful_seeds"], 2)
            self.assertTrue(result["all_validated"])
            items = result["seeds"]
            self.assertEqual(len(items), 2)

            for item in items:
                self.assertEqual(item["groups"], 1)
                self.assertTrue(item["validated"])
                self.assertEqual(
                    item["initial_state"], {"used": 0, "tried": 0, "seen": 0}
                )
                self.assertTrue(Path(item["output_path"]).exists())
                lines = Path(item["output_path"]).read_text().strip().splitlines()
                self.assertEqual(len(lines), 4)
                self.assertEqual(lines[0], "Group 0")

            self.assertNotEqual(items[0]["output_dir"], items[1]["output_dir"])
            self.assertNotEqual(items[0]["output_path"], items[1]["output_path"])

        for key in (
            "used_start_positions",
            "tried_this_group",
            "seen_orders",
            "start_pool",
            "start_pool_idx",
            "_last_start_pos",
        ):
            self.assertNotIn(key, ctx)

    def test_verify_candidate_tasks_retries_after_start_failure(self):
        ctx = self.make_grid_ctx()
        real_target_class = diagnose.generator_main.PointTarget
        calls = {"count": 0}

        class FirstStartFailsTarget(real_target_class):
            def generate_targets_path(self, deadline=None):
                calls["count"] += 1
                if calls["count"] == 1:
                    utils.sample_start_position(self.grid_ctx, deadline=deadline)
                    return []
                return super().generate_targets_path(deadline=deadline)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                diagnose.generator_main, "PointTarget", FirstStartFailsTarget
            ):
                result = diagnose.verify_candidate_tasks(
                    ctx, tmp, seeds=(1,), deadline_seconds=10
                )

        self.assertEqual(calls["count"], 2)
        self.assertEqual(result["successful_seeds"], 1)
        self.assertTrue(result["seeds"][0]["validated"])


if __name__ == "__main__":
    unittest.main()
