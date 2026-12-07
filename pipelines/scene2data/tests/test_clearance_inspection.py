"""精确三角面穿越与机体净空复核。"""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
INSPECT = REPO_ROOT / "pipelines/scene2data/tools/navigation_eval/inspect_clearance.py"


def load_inspect_module():
    spec = importlib.util.spec_from_file_location("inspect_clearance_under_test", INSPECT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_odom(run_dir, samples):
    """samples: (stamp, x, y, z)。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "odom.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["recv_time", "stamp", "x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz"]
        )
        for stamp, x, y, z in samples:
            writer.writerow([stamp, stamp, x, y, z, 0, 0, 0, 1, 0, 0, 0])


def plane_mesh(path, x=1.0, size=5.0):
    vertices = [[x, -size, -size], [x, size, -size], [x, size, size], [x, -size, size]]
    mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2], [0, 2, 3]], process=False)
    mesh.export(path)
    return path


def triangle_mesh(path, vertices):
    mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2]], process=False)
    mesh.export(path)
    return path


class InspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_inspect_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def inspect(self, samples, mesh, name="run", **kwargs):
        run = self.root / name
        write_odom(run, samples)
        output = self.root / f"{name}_out"
        result = self.module.inspect_run(
            run,
            mesh,
            reference_frame="world",
            output_dir=output,
            robot_radius=0.2,
            **kwargs,
        )
        return result, output

    def crossing_samples(self, y=0.0, z=0.0, start=0.5, end=1.5, steps=51):
        return [(100.0 + index * 0.01, start + (end - start) * index / (steps - 1), y, z) for index in range(steps)]

    def test_plane_crossing_is_confirmed_with_triangle_and_time(self):
        mesh = plane_mesh(self.root / "plane.glb")
        result, _ = self.inspect(self.crossing_samples(), mesh)
        self.assertTrue(result["crossings"])
        crossing = result["crossings"][0]
        self.assertEqual(crossing["triangle_id"], 0)
        self.assertAlmostEqual(crossing["point"][0], 1.0, places=6)
        self.assertGreaterEqual(crossing["stamp"], 100.0)
        self.assertEqual(result["case_class"], "confirmed_reference_crossing")

    def test_large_thin_triangle_is_not_missed_by_centroid_sampling(self):
        triangle = triangle_mesh(
            self.root / "thin.glb",
            [[1.0, -2.0, -2.0], [1.0, 2.0, 0.2], [1.0, 0.0, 0.1]],
        )
        result, _ = self.inspect(self.crossing_samples(y=0.0, z=0.05), triangle)
        self.assertTrue(result["crossings"])

    def test_sampling_cell_center_crossing_is_detected(self):
        # 与 evaluate_runs 的旧采样预筛测试同一几何：采样点离面片可能 >1.5 cm。
        yz = np.array(
            [
                [-0.8304820655519722, 0.16380515806937845],
                [0.47184719979595124, 0.591136732286899],
                [0.1770685038787052, -0.7388538835308842],
            ]
        )
        mesh = triangle_mesh(self.root / "cell.glb", [[1.0, y, z] for y, z in yz])
        result, _ = self.inspect(
            [(100.0 + index * 0.02, 0.5 + index * 0.02, 0.0, 0.0) for index in range(51)],
            mesh,
        )
        self.assertTrue(result["crossings"])

    def test_parallel_path_inside_radius_is_confirmed_low_clearance(self):
        mesh = plane_mesh(self.root / "plane.glb")
        samples = [(100.0 + index * 0.01, 0.81, 0.0, 0.0) for index in range(51)]
        result, _ = self.inspect(samples, mesh)
        self.assertFalse(result["crossings"])
        self.assertEqual(result["case_class"], "confirmed_low_clearance")
        self.assertLessEqual(result["clearance"]["upper_bound_m"], 0.2)

    def test_parallel_path_beyond_radius_is_no_risk(self):
        mesh = plane_mesh(self.root / "plane.glb")
        samples = [(100.0 + index * 0.01, 1.3, 0.0, 0.0) for index in range(51)]
        result, _ = self.inspect(samples, mesh)
        self.assertFalse(result["crossings"])
        self.assertEqual(result["case_class"], "no_risk_detected")
        self.assertGreater(result["clearance"]["lower_bound_m"], 0.2)

    def test_endpoints_on_same_side_outside_triangle_do_not_cross(self):
        mesh = triangle_mesh(
            self.root / "small.glb", [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]
        )
        samples = [
            (100.0, 0.5, 4.0, 4.0),
            (100.1, 0.6, 4.0, 4.0),
            (100.2, 0.7, 4.0, 4.0),
        ]
        result, _ = self.inspect(samples, mesh)
        self.assertFalse(result["crossings"])

    def test_zero_length_segment_does_not_crash(self):
        mesh = plane_mesh(self.root / "plane.glb")
        samples = [(100.0, 1.0, 0.0, 0.0), (100.1, 1.0, 0.0, 0.0)]
        result, _ = self.inspect(samples, mesh)
        self.assertFalse(result["crossings"])
        self.assertEqual(result["case_class"], "confirmed_low_clearance")

    def test_open_mesh_keeps_confirmed_crossing(self):
        mesh = plane_mesh(self.root / "plane.glb")
        result, _ = self.inspect(self.crossing_samples(), mesh)
        self.assertTrue(result["reference_open"])
        self.assertTrue(result["crossings"])
        self.assertEqual(result["case_class"], "confirmed_reference_crossing")

    def test_odom_gap_is_not_treated_as_a_known_segment(self):
        mesh = plane_mesh(self.root / "plane.glb")
        samples = [
            (100.0, 0.5, 0.0, 0.0),
            (100.5, 1.5, 0.0, 0.0),
        ]
        result, _ = self.inspect(samples, mesh)
        self.assertFalse(result["crossings"])
        self.assertTrue(result["odom_gaps"])
        self.assertEqual(result["case_class"], "inconclusive_odom_gap")

    def test_outputs_include_json_ply_and_three_views(self):
        mesh = plane_mesh(self.root / "plane.glb")
        _, output = self.inspect(self.crossing_samples(), mesh)
        self.assertTrue((output / "geometry_cases.json").is_file())
        self.assertTrue((output / "trajectory.ply").is_file())
        self.assertTrue((output / "local_geometry.ply").is_file())
        self.assertTrue((output / "views.png").is_file())
        payload = json.loads((output / "geometry_cases.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "zero-foundry/clearance-inspection.v1")


if __name__ == "__main__":
    unittest.main()
