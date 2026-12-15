"""evaluate_runs 的轨迹、净空、分组与配对统计。"""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[3]
EVALUATE = REPO_ROOT / "pipelines/scene2data/tools/navigation_eval/evaluate_runs.py"
PREPARE = (REPO_ROOT / "pipelines/scene2data/tools/navigation_eval"
           / "prepare_crossing_case.py")
sys.path.insert(0, str(REPO_ROOT / "pipelines/scene2data/tests"))
from test_sample_summary import write_trajectory_sample  # noqa: E402


def load_prepare_module():
    spec = importlib.util.spec_from_file_location(
        "prepare_crossing_case_under_test", PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_evaluate_module():
    spec = importlib.util.spec_from_file_location("evaluate_runs_under_test", EVALUATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_odom(run_dir, samples):
    """samples: (stamp, x, y, z, speed)。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "odom.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["recv_time", "stamp", "x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz"]
        )
        for stamp, x, y, z, speed in samples:
            writer.writerow([stamp, stamp, x, y, z, 0, 0, 0, 1, speed, 0, 0])


def write_events(run_dir, events):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def event(kind, stamp, requested=(2.0, 0.0, 0.0), adjusted=None, details=None, target_index=1):
    payload = {
        "schema": "zero-foundry/navigation-event-v1",
        "run_id": "run",
        "target_index": target_index,
        "event": kind,
        "requested": {"x": requested[0], "y": requested[1], "z": requested[2]},
        "adjusted": None if adjusted is None else {"x": adjusted[0], "y": adjusted[1], "z": adjusted[2]},
        "details": details or {},
        "stamp": stamp,
    }
    return payload


def write_collection(
    run_dir,
    group_id="1",
    cycle=1,
    exit_code=0,
    status="complete",
    scene="scene",
    repeat_id="r1",
):
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "zero-foundry/collection-run-v1",
        "run_id": run_dir.name,
        "attempt_id": repeat_id,
        "scene_name": scene,
        "scene_key": scene,
        "group_id": group_id,
        "cycle": cycle,
        "exit_code": exit_code,
        "status": status,
    }
    (run_dir / "collection.json").write_text(json.dumps(payload), encoding="utf-8")


def write_plan(candidate_dir, targets_per_group, scene="scene", discrete=True):
    candidate_dir.mkdir(parents=True, exist_ok=True)
    groups = [
        {"group_id": str(index + 1), "targets_in_group": count, "expected_samples": count}
        for index, count in enumerate(targets_per_group)
    ]
    payload = {
        "schema": "zero-foundry/scene-plan-v1",
        "scene_name": scene,
        "discrete": discrete,
        "groups": groups,
    }
    (candidate_dir / "plan.json").write_text(json.dumps(payload), encoding="utf-8")


def make_success_run(
    candidate_dir, group_id, target_index, cycle=1, scene="scene", repeat_id="r1", **kwargs
):
    run = candidate_dir / "runs" / f"{repeat_id}_g{group_id}_c{cycle}_t{target_index}"
    write_events(
        run,
        [
            event("goal_published", 100.0, requested=(2.0, 0.0, 0.0), target_index=target_index),
            event(
                "reached",
                102.0,
                requested=(2.0, 0.0, 0.0),
                details={"adjusted": False},
                target_index=target_index,
            ),
        ],
    )
    write_odom(
        run,
        [
            (100.0 + i * 0.1, i * 0.1, 0.0, 0.0, 0.0 if i in (0, 20) else 1.0)
            for i in range(21)
        ],
    )
    write_collection(run, group_id=group_id, cycle=cycle, scene=scene, repeat_id=repeat_id)
    return run


def make_timeout_run(
    candidate_dir, group_id, target_index, cycle=1, scene="scene", repeat_id="r1"
):
    run = candidate_dir / "runs" / f"{repeat_id}_g{group_id}_c{cycle}_t{target_index}_timeout"
    write_events(run, [event("goal_published", 100.0, target_index=target_index)])
    write_odom(run, [(100.0, 0.0, 0.0, 0.0, 0.0), (100.1, 0.1, 0.0, 0.0, 1.0)])
    write_collection(
        run,
        group_id=group_id,
        cycle=cycle,
        exit_code=1,
        status="timeout",
        scene=scene,
        repeat_id=repeat_id,
    )
    return run


def write_group_result(candidate_dir, repeat_id, group_id, status="complete"):
    directory = candidate_dir / "group_results"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{repeat_id}_group_{group_id}.json").write_text(
        json.dumps(
            {
                "schema": "zero-foundry/group-result-v1",
                "attempt_id": repeat_id,
                "group_id": str(group_id),
                "status": status,
            }
        ),
        encoding="utf-8",
    )


def wall_mesh(path, x=1.0, size=1.0):
    vertices = [
        [x, -size, -size],
        [x, size, -size],
        [x, size, size],
        [x, -size, size],
    ]
    faces = [[0, 1, 2], [0, 2, 3]]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(path)
    return path


def box_mesh(path, center=(100.0, 100.0, 100.0), extent=2.0):
    mesh = trimesh.creation.box(extents=[extent, extent, extent])
    mesh.apply_translation(center)
    mesh.export(path)
    return path


def load_mesh_module():
    path = REPO_ROOT / "pipelines/scene2data/tools/splat-transform_tools/mesh_to_pcd.py"
    spec = importlib.util.spec_from_file_location("mesh_to_pcd_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_evaluate_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def evaluate_one(self, run, reference_mesh=None, reference_frame="world"):
        experiment = run.parent.parent
        result = self.module.evaluate_experiment(
            experiment,
            reference_mesh=reference_mesh,
            reference_frame=reference_frame,
            robot_radius=0.2,
            segment_step=0.02,
            clearance_spacing=0.03,
            output_dir=self.root / "out",
        )
        return result, result["rows"][0]

    def test_path_length_and_duration_from_synthetic_odom(self):
        run = make_success_run(self.root / "exp", "1", 1)
        _, row = self.evaluate_one(run)
        self.assertEqual(row["result"], "reached_requested")
        self.assertAlmostEqual(float(row["path_length_m"]), 2.0, places=6)
        self.assertAlmostEqual(float(row["duration_s"]), 2.0, places=6)

    def test_pause_detection_excludes_start_grace(self):
        run = self.root / "exp" / "runs" / "pause"
        write_events(run, [event("goal_published", 100.0, requested=(10.0, 0.0, 0.0))])
        samples = [(100.0 + i * 0.2, 0.5, 0.0, 0.0, 1.0) for i in range(5)]
        samples += [(102.0 + i * 0.2, 0.5, 0.0, 0.0, 0.0) for i in range(11)]
        samples += [(104.2, 0.6, 0.0, 0.0, 0.0)]
        write_odom(run, samples)
        write_collection(run)
        _, row = self.evaluate_one(run)
        self.assertGreaterEqual(int(row["pause_count"]), 1)
        self.assertGreaterEqual(float(row["pause_duration_s"]), 1.8)

    def test_odom_gap_and_missing_odom_are_not_safe(self):
        gap_run = self.root / "exp" / "runs" / "gap"
        write_events(
            gap_run,
            [
                event("goal_published", 100.0),
                event("reached", 101.0, details={"adjusted": False}),
            ],
        )
        write_odom(gap_run, [(100.0, 0.0, 0.0, 0.0, 0.0), (100.1, 0.1, 0.0, 0.0, 1.0), (100.8, 0.2, 0.0, 0.0, 0.0)])
        write_collection(gap_run)
        _, gap_row = self.evaluate_one(gap_run)
        self.assertAlmostEqual(float(gap_row["max_odom_gap_s"]), 0.7, places=6)
        self.assertEqual(str(gap_row["data_gap"]).lower(), "true")
        self.assertEqual(str(gap_row["safe_completion"]).lower(), "false")

        missing_run = self.root / "exp2" / "runs" / "missing"
        write_events(
            missing_run,
            [
                event("goal_published", 100.0),
                event("reached", 101.0, details={"adjusted": False}),
            ],
        )
        write_collection(missing_run)
        _, missing_row = self.evaluate_one(missing_run)
        self.assertEqual(missing_row["result"], "missing_data")
        self.assertEqual(str(missing_row["safe_completion"]).lower(), "false")

    def test_crossing_at_sampling_cell_center_is_detected(self):
        # 这个三角形的重心网格在单元中心留下 >0.015m 的空隙；旧实现会因此跳过交点检查
        yz = np.array(
            [
                [-0.8304820655519722, 0.16380515806937845],
                [0.47184719979595124, 0.591136732286899],
                [0.1770685038787052, -0.7388538835308842],
            ]
        )
        vertices = [[1.0, y, z] for y, z in yz]
        wall = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2]], process=False)
        wall_path = self.root / "wall_cell_triangle.glb"
        wall.export(wall_path)
        samples = load_mesh_module().sample_surface(wall, 0.03).astype(np.float64)
        ys = np.linspace(yz[:, 0].min(), yz[:, 0].max(), 120)
        zs = np.linspace(yz[:, 1].min(), yz[:, 1].max(), 120)
        grid = np.array([[1.0, y, z] for y in ys for z in zs], dtype=np.float64)
        v0 = yz[1] - yz[0]
        v1 = yz[2] - yz[0]
        v2 = grid[:, 1:] - yz[0]
        denominator = v0[0] * v1[1] - v1[0] * v0[1]
        a = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / denominator
        b = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / denominator
        inside = (a >= 0) & (b >= 0) & (a + b <= 1)
        grid = grid[inside]
        distances, _ = cKDTree(samples).query(grid)
        best = int(np.argmax(distances))
        self.assertGreater(float(distances[best]), 0.015)
        y0, z0 = float(grid[best, 1]), float(grid[best, 2])

        run = self.root / "exp" / "runs" / "cell_center"
        write_events(
            run,
            [
                event("goal_published", 100.0, requested=(1.5, y0, z0)),
                event("reached", 102.0, requested=(1.5, y0, z0), details={"adjusted": False}),
            ],
        )
        write_odom(
            run,
            [(100.0 + i * 0.02, 0.5 + i * 0.02, y0, z0, 1.0) for i in range(51)],
        )
        write_collection(run)
        _, row = self.evaluate_one(run, reference_mesh=wall_path)
        self.assertEqual(str(row["crossed_surface"]).lower(), "true")
        self.assertLessEqual(float(row["clearance_lower_bound_m"]), 0.0)

    def test_boundary_odom_gap_blocks_safe_completion(self):
        run = self.root / "exp" / "runs" / "boundary_gap"
        write_events(
            run,
            [
                event("goal_published", 100.0, requested=(2.0, 0.0, 0.0)),
                event("reached", 101.5, requested=(2.0, 0.0, 0.0), details={"adjusted": False}),
            ],
        )
        write_odom(run, [(100.0, 0.0, 0.0, 0.0, 1.0), (100.1, 0.1, 0.0, 0.0, 1.0), (100.2, 0.2, 0.0, 0.0, 0.0)])
        write_collection(run)
        reference = box_mesh(self.root / "far_box.glb")
        _, row = self.evaluate_one(run, reference_mesh=reference)
        self.assertEqual(str(row["data_gap"]).lower(), "true")
        self.assertGreaterEqual(float(row["max_odom_gap_s"]), 1.2)
        self.assertEqual(str(row["safe_completion"]).lower(), "false")

    def test_open_mesh_failure_is_definite_and_safe_rate_not_evaluated(self):
        run = self.root / "exp" / "runs" / "open_timeout"
        write_events(run, [event("goal_published", 100.0, requested=(0.0, 1.0, 0.0))])
        write_odom(run, [(100.0 + i * 0.2, 0.0, -1.0 + i * 0.2, 0.0, 1.0) for i in range(11)])
        write_collection(run, exit_code=1, status="timeout")
        reference = wall_mesh(self.root / "open_timeout.glb", x=5.0)
        result, row = self.evaluate_one(run, reference_mesh=reference)
        self.assertEqual(str(row["safe_completion"]).lower(), "false")
        self.assertEqual(
            result["summary"]["candidates"]["experiment"]["safe_completion_rate"], "not_evaluated"
        )

    def test_timeout_duration_ends_at_last_odom_not_adjustment(self):
        run = self.root / "exp" / "runs" / "timeout_adjusted"
        write_events(
            run,
            [
                event("goal_published", 100.0),
                event("goal_adjusted", 100.1, adjusted=(2.1, 0.0, 0.0)),
            ],
        )
        write_odom(run, [(100.0 + i * 0.5, i * 0.5, 0.0, 0.0, 1.0) for i in range(11)])
        write_collection(run, exit_code=1, status="timeout")
        _, row = self.evaluate_one(run)
        self.assertEqual(row["result"], "timeout")
        self.assertAlmostEqual(float(row["duration_s"]), 5.0, places=6)

    def test_adjusted_goal_is_not_counted_as_requested(self):
        run = self.root / "exp" / "runs" / "adjusted"
        write_events(
            run,
            [
                event("goal_published", 100.0, requested=(2.0, 0.0, 0.0)),
                event("goal_adjusted", 100.2, requested=(2.0, 0.0, 0.0), adjusted=(2.5, 0.0, 0.0)),
                event("reached", 102.0, requested=(2.0, 0.0, 0.0), adjusted=(2.5, 0.0, 0.0), details={"adjusted": True}),
            ],
        )
        write_odom(run, [(100.0, 0.0, 0.0, 0.0, 0.0), (101.0, 1.0, 0.0, 0.0, 1.0), (102.0, 2.5, 0.0, 0.0, 0.0)])
        write_collection(run)
        _, row = self.evaluate_one(run)
        self.assertEqual(row["result"], "reached_adjusted")
        self.assertEqual(int(row["reached_requested"]), 0)
        self.assertEqual(int(row["reached_adjusted"]), 1)
        self.assertEqual(int(row["reached_any"]), 1)

    def test_thin_wall_crossing_is_detected_even_with_far_endpoints(self):
        run = self.root / "exp" / "runs" / "cross"
        write_events(
            run,
            [
                event("goal_published", 100.0, requested=(2.0, 0.0, 0.0)),
                event("reached", 102.0, requested=(2.0, 0.0, 0.0), details={"adjusted": False}),
            ],
        )
        write_odom(run, [(100.0 + i * 0.1, i * 0.2, 0.0, 0.0, 1.0) for i in range(11)])
        write_collection(run)
        mesh = wall_mesh(self.root / "wall.glb", x=1.0)
        _, row = self.evaluate_one(run, reference_mesh=mesh)
        self.assertEqual(str(row["crossed_surface"]).lower(), "true")
        self.assertEqual(str(row["clearance_violation"]).lower(), "true")
        self.assertLessEqual(float(row["clearance_lower_bound_m"]), 0.0)

    def test_radius_graze_violates_without_crossing(self):
        run = self.root / "exp" / "runs" / "graze"
        write_events(
            run,
            [
                event("goal_published", 100.0, requested=(0.0, 1.0, 0.0)),
                event("reached", 102.0, requested=(0.0, 1.0, 0.0), details={"adjusted": False}),
            ],
        )
        write_odom(run, [(100.0 + i * 0.2, 0.0, -1.0 + i * 0.2, 0.0, 1.0) for i in range(11)])
        write_collection(run)
        mesh = wall_mesh(self.root / "wall_graze.glb", x=0.1)
        _, row = self.evaluate_one(run, reference_mesh=mesh)
        self.assertEqual(str(row["clearance_violation"]).lower(), "true")
        self.assertEqual(str(row["crossed_surface"]).lower(), "false")
        self.assertGreater(float(row["clearance_lower_bound_m"]), 0.0)

    def test_open_mesh_records_uncertainty(self):
        run = self.root / "exp" / "runs" / "open"
        write_events(
            run,
            [
                event("goal_published", 100.0, requested=(0.0, 1.0, 0.0)),
                event("reached", 102.0, requested=(0.0, 1.0, 0.0), details={"adjusted": False}),
            ],
        )
        write_odom(run, [(100.0 + i * 0.2, 0.0, -1.0 + i * 0.2, 0.0, 1.0) for i in range(11)])
        write_collection(run)
        mesh = wall_mesh(self.root / "wall_open.glb", x=2.0)
        result, row = self.evaluate_one(run, reference_mesh=mesh)
        self.assertEqual(str(row["reference_open"]).lower(), "true")
        self.assertEqual(str(row["safe_completion"]), "not_evaluated")
        self.assertTrue(result["summary"]["reference_open"])

    def test_without_reference_mesh_geometry_is_not_evaluated(self):
        run = make_success_run(self.root / "exp", "1", 1)
        result, row = self.evaluate_one(run, reference_mesh=None)
        self.assertEqual(str(row["geometry_evaluated"]).lower(), "false")
        self.assertEqual(row["clearance_lower_bound_m"], "not_evaluated")
        self.assertEqual(row["safe_completion"], "not_evaluated")
        self.assertFalse(result["summary"]["geometry_evaluated"])


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_evaluate_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def build_candidates(self):
        experiment = self.root / "experiment"
        for name in ("final", "gaussian", "faces"):
            write_plan(experiment / name, [2, 2], scene="scene")
        # final: first cycle fails task 1-1, retry succeeds; other three succeed
        make_timeout_run(experiment / "final", "1", 1, cycle=1)
        make_success_run(experiment / "final", "1", 1, cycle=2)
        make_success_run(experiment / "final", "1", 2)
        make_success_run(experiment / "final", "2", 1)
        make_success_run(experiment / "final", "2", 2)
        # gaussian: only 1-1 succeeds
        make_success_run(experiment / "gaussian", "1", 1)
        for group, target in (("1", 2), ("2", 1), ("2", 2)):
            make_timeout_run(experiment / "gaussian", group, target)
        # faces: 1-1 and 1-2 succeed
        make_success_run(experiment / "faces", "1", 1)
        make_success_run(experiment / "faces", "1", 2)
        for group, target in (("2", 1), ("2", 2)):
            make_timeout_run(experiment / "faces", group, target)
        return experiment

    def test_first_attempt_clusters_and_paired_differences(self):
        experiment = self.build_candidates()
        result = self.module.evaluate_experiment(
            experiment,
            output_dir=self.root / "out",
            bootstrap=500,
        )
        summary = result["summary"]
        candidates = summary["candidates"]
        self.assertEqual(candidates["final"]["tasks_frozen"], 4)
        self.assertAlmostEqual(candidates["final"]["reached_requested_rate"], 0.75)
        self.assertAlmostEqual(candidates["gaussian"]["reached_requested_rate"], 0.25)
        self.assertAlmostEqual(candidates["faces"]["reached_requested_rate"], 0.5)

        paired = summary["paired"]
        self.assertIn("gaussian", paired)
        self.assertEqual(paired["gaussian"]["n"], 4)
        self.assertAlmostEqual(paired["gaussian"]["reached_requested"]["diff"], 0.5)
        self.assertLessEqual(
            paired["gaussian"]["reached_requested"]["ci_low"],
            paired["gaussian"]["reached_requested"]["diff"],
        )
        self.assertGreaterEqual(
            paired["gaussian"]["reached_requested"]["ci_high"],
            paired["gaussian"]["reached_requested"]["diff"],
        )
        # 同一任务的 cycle 1/2 只按首次结果进入配对
        self.assertEqual(paired["gaussian"]["reached_requested"]["discordant_final_only"], 3)
        self.assertEqual(paired["gaussian"]["reached_requested"]["discordant_baseline_only"], 1)

    def test_missing_tasks_are_in_frozen_denominator(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [2, 2], scene="scene")
        make_success_run(experiment / "final", "1", 1)
        result = self.module.evaluate_experiment(experiment, output_dir=self.root / "out")
        summary = result["summary"]
        self.assertEqual(summary["candidates"]["final"]["tasks_frozen"], 4)
        self.assertEqual(summary["candidates"]["final"]["tasks_observed"], 1)
        self.assertEqual(summary["candidates"]["final"]["missing_tasks"], 3)
        self.assertAlmostEqual(summary["candidates"]["final"]["reached_requested_rate"], 0.25)
        self.assertAlmostEqual(summary["candidates"]["final"]["missing_data_rate"], 0.75)

    def test_repeat_runs_are_clustered_per_task(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [1], scene="scene")
        make_timeout_run(experiment / "final", "1", 1, cycle=1)
        make_success_run(experiment / "final", "1", 1, cycle=2)
        result = self.module.evaluate_experiment(experiment, output_dir=self.root / "out")
        candidate = result["summary"]["candidates"]["final"]
        self.assertAlmostEqual(candidate["reached_requested_rate"], 0.0)
        self.assertAlmostEqual(candidate["repeat_reached_requested_rate"], 0.5)
        self.assertEqual(candidate["repeat_task_n"], 1)

    def test_continuous_plan_is_rejected(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [1], scene="scene", discrete=False)
        with self.assertRaises(ValueError):
            self.module.evaluate_experiment(experiment, output_dir=self.root / "out")

    def test_group_failure_before_first_goal_is_attributed_to_tasks(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [2], scene="scene")
        run = experiment / "final" / "runs" / "timeout_before_goal"
        write_events(run, [])
        write_odom(run, [(100.0, 0.0, 0.0, 0.0, 0.0), (100.1, 0.1, 0.0, 0.0, 1.0)])
        write_collection(run, cycle=1, exit_code=1, status="timeout", scene="scene")
        result = self.module.evaluate_experiment(experiment, output_dir=self.root / "out")
        candidate = result["summary"]["candidates"]["final"]
        self.assertAlmostEqual(candidate["timeout_rate"], 1.0)
        self.assertAlmostEqual(candidate["missing_data_rate"], 0.0)
        rows = [row for row in result["rows"] if row["candidate"] == "final"]
        self.assertTrue(rows)
        self.assertTrue(all(row["first_result"] == "timeout" for row in rows))

    def test_candidate_without_runs_is_counted_as_missing_data(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [2], scene="scene")
        result = self.module.evaluate_experiment(experiment, output_dir=self.root / "out")
        candidate = result["summary"]["candidates"]["final"]
        self.assertEqual(candidate["tasks_frozen"], 2)
        self.assertAlmostEqual(candidate["missing_data_rate"], 1.0)

    def test_archive_group_results_are_reported_separately(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [1], scene="scene")
        make_success_run(experiment / "final", "1", 1)
        group_results = experiment / "final" / "group_results"
        group_results.mkdir()
        (group_results / "group_1.json").write_text(json.dumps({"status": "complete"}))
        (group_results / "group_2.json").write_text(json.dumps({"status": "failed"}))
        result = self.module.evaluate_experiment(experiment, output_dir=self.root / "out")
        candidate = result["summary"]["candidates"]["final"]
        self.assertEqual(candidate["archive_groups_total"], 2)
        self.assertEqual(candidate["archive_groups_complete"], 1)
        self.assertAlmostEqual(candidate["archive_complete_rate"], 0.5)

    def test_invalid_numeric_options_are_rejected(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [1], scene="scene")
        make_success_run(experiment / "final", "1", 1)
        with self.assertRaises(ValueError):
            self.module.evaluate_experiment(experiment, segment_step=0)
        with self.assertRaises(ValueError):
            self.module.evaluate_experiment(experiment, bootstrap=0)
        with self.assertRaises(ValueError):
            self.module.evaluate_experiment(experiment, clearance_spacing=0)

    def test_outputs_are_written(self):
        experiment = self.build_candidates()
        out = self.root / "out"
        self.module.evaluate_experiment(experiment, output_dir=out, bootstrap=100)
        self.assertTrue((out / "per_target.csv").is_file())
        self.assertTrue((out / "summary.json").is_file())
        self.assertTrue((out / "report.md").is_file())
        with (out / "per_target.csv").open(encoding="utf-8") as handle:
            header = next(csv.reader(handle))
        self.assertIn("first_result", header)
        self.assertIn("clearance_lower_bound_m", header)
        report = (out / "report.md").read_text(encoding="utf-8")
        self.assertIn("not_evaluated", report)
        self.assertIn("参考 mesh", report)


class RequestedPositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_evaluate_module()

    @staticmethod
    def sample(stamp, x, speed=0.0):
        return {
            "stamp": stamp,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "vx": speed,
            "vy": 0.0,
            "vz": 0.0,
        }

    def test_adjusted_goal_can_still_satisfy_original_position_tolerance(self):
        samples = [self.sample(100.0 + index * 0.1, 2.08) for index in range(8)]
        result = self.module.requested_position_arrival(samples, (2.0, 0.0, 0.0))
        self.assertEqual(result["status"], "observed")
        self.assertAlmostEqual(result["reached_at"], 100.0, places=6)

    def test_brief_pass_through_is_not_stable_arrival(self):
        samples = [self.sample(100.0 + index * 0.1, 2.08) for index in range(3)]
        samples += [self.sample(100.3 + index * 0.1, 5.0, speed=1.0) for index in range(4)]
        result = self.module.requested_position_arrival(samples, (2.0, 0.0, 0.0))
        self.assertEqual(result["status"], "not_observed")

    def test_gap_inside_hold_window_is_unknown(self):
        samples = [self.sample(100.0 + index * 0.1, 2.08) for index in range(3)]
        samples += [self.sample(100.6 + index * 0.1, 2.08) for index in range(3)]
        result = self.module.requested_position_arrival(samples, (2.0, 0.0, 0.0))
        self.assertEqual(result["status"], "unknown")

    def test_missing_samples_are_unknown_not_not_observed(self):
        result = self.module.requested_position_arrival([], (2.0, 0.0, 0.0))
        self.assertEqual(result["status"], "unknown")

    def test_missing_reached_event_with_odom_arrival_keeps_event_missing(self):
        run = self.root / "exp" / "runs" / "missing_event"
        write_events(run, [event("goal_published", 100.0, requested=(2.0, 0.0, 0.0))])
        write_odom(run, [(100.0 + index * 0.1, 2.0, 0.0, 0.0, 0.0) for index in range(11)])
        write_collection(run)
        _, row = self.evaluate_one(run)
        self.assertEqual(row["result"], "missing_data")
        self.assertFalse(row["reached_event"])
        self.assertEqual(row["requested_position_status"], "observed")
        self.assertAlmostEqual(float(row["requested_position_reached_at"]), 100.0, places=6)

    def test_next_task_samples_are_not_borrowed(self):
        run = self.root / "exp" / "runs" / "two_tasks"
        write_events(
            run,
            [
                event("goal_published", 100.0, requested=(2.0, 0.0, 0.0), target_index=1),
                event("goal_published", 110.0, requested=(2.0, 0.0, 0.0), target_index=2),
                event(
                    "reached",
                    111.0,
                    requested=(2.0, 0.0, 0.0),
                    details={"adjusted": False},
                    target_index=2,
                ),
            ],
        )
        write_odom(
            run,
            [(100.0 + index * 0.1, 2.0, 0.0, 0.0, 0.0) for index in range(4)]
            + [(110.0 + index * 0.1, 2.0, 0.0, 0.0, 0.0) for index in range(11)],
        )
        write_collection(run)
        result = self.evaluate_one(run)[0]
        first = [row for row in result["rows"] if row["target_index"] == 1][0]
        second = [row for row in result["rows"] if row["target_index"] == 2][0]
        self.assertEqual(first["requested_position_status"], "not_observed")
        self.assertEqual(second["requested_position_status"], "observed")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def evaluate_one(self, run):
        result = self.module.evaluate_experiment(
            run.parent.parent,
            output_dir=self.root / "out",
        )
        return result, result["rows"][0]


class V2SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_evaluate_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pause_median_includes_zero_and_conditional_median_is_separate(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [1] * 10, scene="scene")
        for group_id in range(1, 10):
            make_success_run(experiment / "final", str(group_id), 1)
        run = experiment / "final" / "runs" / "r1_g10_c1"
        write_events(
            run,
            [event("goal_published", 100.0, requested=(10.0, 0.0, 0.0), target_index=1)],
        )
        write_odom(run, [(100.0 + index * 0.2, 0.0, 0.0, 0.0, 0.0) for index in range(261)])
        write_collection(run, group_id="10", exit_code=1, status="timeout")
        result = self.module.evaluate_experiment(experiment, output_dir=self.root / "out")
        candidate = result["summary"]["candidates"]["final"]
        self.assertAlmostEqual(candidate["pause_median_s"], 0.0)
        self.assertAlmostEqual(candidate["pause_task_rate"], 0.1)
        self.assertGreater(candidate["pause_median_conditional_s"], 49.0)

    def test_repeats_are_distinct_trials_and_group_success_is_separate(self):
        experiment = self.root / "experiment"
        (experiment).mkdir(parents=True)
        write_plan(experiment / "final", [1], scene="scene")
        (experiment / "experiment.json").write_text(
            json.dumps({"experiment_id": "fixture", "repeats": 2}), encoding="utf-8"
        )
        make_timeout_run(experiment / "final", "1", 1, repeat_id="r1")
        make_success_run(experiment / "final", "1", 1, repeat_id="r2")
        write_group_result(experiment / "final", "r1", "1", status="failed")
        write_group_result(experiment / "final", "r2", "1", status="complete")
        result = self.module.evaluate_experiment(experiment, output_dir=self.root / "out")
        candidate = result["summary"]["candidates"]["final"]
        self.assertEqual(candidate["tasks_frozen"], 1)
        self.assertEqual(candidate["trials_frozen"], 2)
        self.assertEqual(candidate["trials_observed"], 2)
        self.assertAlmostEqual(candidate["reached_requested_rate"], 0.5)
        self.assertAlmostEqual(candidate["repeat_reached_requested_rate"], 0.5)
        self.assertEqual(candidate["repeat_task_n"], 1)
        self.assertEqual(candidate["archive_groups_total"], 2)
        self.assertEqual(candidate["archive_groups_complete"], 1)
        repeat_ids = {row["repeat_id"] for row in result["rows"]}
        self.assertEqual(repeat_ids, {"r1", "r2"})

    def test_incomplete_path_is_marked_and_excluded_from_path_efficiency(self):
        run = self.root / "exp" / "runs" / "path_gap"
        write_events(
            run,
            [
                event("goal_published", 100.0, requested=(2.0, 0.0, 0.0)),
                event("reached", 102.0, requested=(2.0, 0.0, 0.0), details={"adjusted": False}),
            ],
        )
        write_odom(
            run,
            [
                (100.0, 0.0, 0.0, 0.0, 1.0),
                (100.1, 0.1, 0.0, 0.0, 1.0),
                (100.2, 0.2, 0.0, 0.0, 1.0),
                (100.8, 1.0, 0.0, 0.0, 1.0),
                (100.9, 1.1, 0.0, 0.0, 0.0),
            ],
        )
        write_collection(run)
        result = self.module.evaluate_experiment(self.root / "exp", output_dir=self.root / "out")
        row = [item for item in result["rows"] if item["run_id"] == run.name][0]
        self.assertFalse(row["path_complete"])
        self.assertGreaterEqual(row["path_gap_count"], 1)
        candidate = result["summary"]["candidates"]["experiment"]
        self.assertEqual(candidate["path_any_n"], 0)

    def test_exact_inspection_result_is_attached_without_replacing_sampled_metrics(self):
        run = make_success_run(self.root / "exp", "1", 1)
        inspection = run / "clearance_inspection"
        inspection.mkdir()
        (inspection / "geometry_cases.json").write_text(
            json.dumps(
                {
                    "case_class": "confirmed_reference_crossing",
                    "crossings": [{"stamp": 101.0, "triangle_id": 7}],
                    "clearance": {
                        "lower_bound_m": -0.01,
                        "upper_bound_m": 0.0,
                        "closest_triangle_id": 7,
                    },
                }
            ),
            encoding="utf-8",
        )
        result = self.module.evaluate_experiment(
            self.root / "exp", output_dir=self.root / "out"
        )
        row = [item for item in result["rows"] if item["run_id"] == run.name][0]
        self.assertEqual(row["inspection_case_class"], "confirmed_reference_crossing")
        self.assertTrue(row["inspection_crossed_surface"])
        self.assertEqual(row["inspection_closest_triangle_id"], 7)
        self.assertEqual(row["clearance_lower_bound_m"], "not_evaluated")
        self.assertIn("clearance_lower_bound_m", row)

    def test_output_schema_is_v2_and_contains_alignment_fields(self):
        experiment = self.root / "experiment"
        write_plan(experiment / "final", [1], scene="scene")
        make_success_run(experiment / "final", "1", 1)
        self.module.evaluate_experiment(experiment, output_dir=self.root / "out")
        summary = json.loads((self.root / "out" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["schema"], "zero-foundry/navigation-eval.v2")
        with (self.root / "out" / "per_target.csv").open(encoding="utf-8") as handle:
            header = next(csv.reader(handle))
        for field in (
            "repeat_id",
            "goal_was_adjusted",
            "requested_position_status",
            "requested_position_reached_at",
            "path_complete",
        ):
            self.assertIn(field, header)


class CollectionSceneDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.module = load_prepare_module()

    def write_sample(self, directory, group_id=None, target_index=None,
                     sequence_id=None):
        write_trajectory_sample(directory)
        record = {
            "schema": "zero-foundry/sample-v1", "status": "ok",
            "exit_code": 0, "frames": 3, "rgb_frames": 0,
            "depth_frames": 3, "record_color": 0, "record_depth": 1,
        }
        if group_id is not None:
            record["group_id"] = group_id
            record["target_index"] = target_index
            record["sequence_id"] = sequence_id
        (Path(directory) / "record.json").write_text(
            json.dumps(record), encoding="utf-8")
        return Path(directory)

    def test_explicit_collection_scene_finds_flat_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = self.write_sample(
                root / "scene" / "group_001_target_001", "1", 1,
                "group_001_target_001")
            run_dir = root / "run"
            run_dir.mkdir()
            identity = {"group_id": "1", "target_index": 1}
            self.assertIsNone(self.module.discover_data_dir(run_dir, identity))
            found = self.module.discover_data_dir(
                run_dir, identity, collection_scene_dir=root / "scene")
            self.assertEqual(found.resolve(), sample.resolve())

    def test_explicit_collection_scene_finds_grouped_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = self.write_sample(root / "scene" / "1" / "2")
            run_dir = root / "run"
            run_dir.mkdir()
            found = self.module.discover_data_dir(
                run_dir, {"group_id": "1", "target_index": 2},
                collection_scene_dir=root / "scene")
            self.assertEqual(found.resolve(), sample.resolve())


if __name__ == "__main__":
    unittest.main()
