"""穿面诊断案例冻结：身份、交点窗口、参考面与输入摘要。"""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
PREPARE = REPO_ROOT / "pipelines/scene2data/tools/navigation_eval/prepare_crossing_case.py"


def load_prepare_module():
    spec = importlib.util.spec_from_file_location("prepare_crossing_case_under_test", PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ODOM_HEADER = ["recv_time", "stamp", "x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz"]


def write_odom(run_dir, samples):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "odom.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(ODOM_HEADER)
        for stamp, x, y, z in samples:
            writer.writerow([stamp, stamp, x, y, z, 0, 0, 0, 1, 0, 0, 0])


def write_events(run_dir, run_id, requested, adjusted, target_index=1, reached=110.0):
    run_dir.mkdir(parents=True, exist_ok=True)
    events = [
        {
            "schema": "zero-foundry/navigation-event-v1",
            "run_id": run_id,
            "target_index": target_index,
            "event": "goal_published",
            "requested": {"x": requested[0], "y": requested[1], "z": requested[2]},
            "adjusted": None,
            "details": {"yaw": 0.5},
            "stamp": 100.0,
        },
        {
            "schema": "zero-foundry/navigation-event-v1",
            "run_id": run_id,
            "target_index": target_index,
            "event": "goal_adjusted",
            "requested": {"x": requested[0], "y": requested[1], "z": requested[2]},
            "adjusted": {"x": adjusted[0], "y": adjusted[1], "z": adjusted[2]},
            "details": {"offset": 0.1, "adjusted": True},
            "stamp": 100.1,
        },
        {
            "schema": "zero-foundry/navigation-event-v1",
            "run_id": run_id,
            "target_index": target_index,
            "event": "reached",
            "requested": {"x": requested[0], "y": requested[1], "z": requested[2]},
            "adjusted": {"x": adjusted[0], "y": adjusted[1], "z": adjusted[2]},
            "details": {"adjusted": True, "hold_time": 0.5},
            "stamp": reached,
        },
    ]
    with (run_dir / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def write_collection(run_dir, run_id, repeat_id, group_id="2", target_index=1):
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "zero-foundry/collection-run-v1",
        "run_id": run_id,
        "scene_name": "scene",
        "scene_key": "final",
        "attempt_id": repeat_id,
        "group_id": group_id,
        "cycle": 1,
        "exit_code": 0,
        "status": "complete",
        "started_at": "2026-12-05T10:00:00+0800",
        "finished_at": "2026-12-05T10:01:00+0800",
    }
    (run_dir / "collection.json").write_text(json.dumps(payload), encoding="utf-8")


def write_plan(plan_dir, requested=(5.0, 1.0, 0.2)):
    plan_dir.mkdir(parents=True, exist_ok=True)
    (plan_dir / "all_tasks.txt").write_text(
        "Group 1\n0.0 0.0 1.4 0 0 0\n9.0 9.0 1.0 0 0 0 0.0\n"
        f"Group 2\n0.0 0.0 1.4 0 0 0\n"
        f"{requested[0]} {requested[1]} {requested[2]} 0.1 0.1 0.0 0.5\n",
        encoding="utf-8",
    )
    (plan_dir / "prompts.txt").write_text("Group 1\nMove one\nGroup 2\nMove two\n", encoding="utf-8")
    (plan_dir / "offset.txt").write_text("0.0 0.0 0.0\n", encoding="utf-8")
    (plan_dir / "plan.json").write_text(
        json.dumps(
            {
                "groups": [
                    {"group_id": "1", "targets_in_group": 1},
                    {"group_id": "2", "targets_in_group": 1},
                ]
            }
        ),
        encoding="utf-8",
    )


def write_mesh(scene_dir, frame="world"):
    output = scene_dir / "output"
    output.mkdir(parents=True, exist_ok=True)
    vertices = [
        [-1.0, -1.0, 0.75],
        [1.0, -1.0, 0.75],
        [0.0, 1.0, 0.75],
        [-1.0, -1.0, 0.45],
        [1.0, -1.0, 0.45],
        [0.0, 1.0, 0.45],
    ]
    mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2], [5, 4, 3]], process=False)
    mesh.export(output / "3dgs.collision.glb")
    (output / "mesh_surface.pcd").write_text("VERSION .7\n", encoding="utf-8")


def write_geometry(geometry_path, run_dir, frame="world"):
    payload = {
        "schema": "zero-foundry/clearance-inspection.v1",
        "run_dir": str(run_dir),
        "reference_frame": frame,
        "reference_mesh": str(Path(run_dir).parents[2] / "unused.glb"),
        "crossings": [
            {
                "stamp": 105.0,
                "point": [0.0, 0.0, 0.75],
                "triangle_id": 0,
                "segment_start_stamp": 104.0,
                "segment_end_stamp": 105.0,
                "raw_odom_interval_s": 1.0,
                "time_fraction": 1.0,
            },
            {
                "stamp": 107.5,
                "point": [0.0, 0.0, 0.45],
                "triangle_id": 1,
                "segment_start_stamp": 106.0,
                "segment_end_stamp": 108.0,
                "raw_odom_interval_s": 2.0,
                "time_fraction": 0.75,
            },
        ],
        "clearance": {"status": "confirmed_low_clearance"},
    }
    geometry_path.write_text(json.dumps(payload), encoding="utf-8")


def write_data_sample(root, frames=3, color=True):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "depth.npy",
            np.full((frames, 480, 640), 10.0, dtype=np.float32))
    if color:
        np.save(root / "rgb.npy",
                np.zeros((frames, 480, 640, 3), dtype=np.uint8))
    np.savez(
        root / "trajectory.npz",
        p=np.tile(np.array([1.0, 2.0, 3.0], dtype=np.float64), (frames, 1)),
        v=np.zeros((frames, 3), dtype=np.float64),
        a=np.zeros((frames, 3), dtype=np.float64),
        j=np.zeros((frames, 3), dtype=np.float64),
        q=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                  (frames, 1)),
    )
    np.save(root / "timestamps.npy",
            np.arange(frames, dtype=np.float64) / 30.0)
    (root / "meta.json").write_text(json.dumps({
        "camera": {
            "frame_id": "camera", "width": 640, "height": 480,
            "K": [618.6, 0, 320, 0, 618.6, 240, 0, 0, 1], "D": [0] * 5,
            "R": np.eye(3).reshape(-1).tolist(),
            "P": [618.6, 0, 320, 0, 0, 618.6, 240, 0, 0, 0, 1, 0],
            "pitch_deg": 0.0, "pitch_source": "identity_extrinsics",
            "intrinsics_source": "meta_camera", "body_extrinsics": None},
        "depth_scale_m": 1.0, "depth_invalid_value": "nan",
        "timestamps_unit": "seconds",
        "time_sampling": "uniform" if frames > 1 else "source_pts",
        "fps": 30.0 if frames > 1 else None,
        "state_frame": "world", "coordinate_domain": "scene:test",
        "pose_subject": "body", "subject_axes": "unspecified",
        "reference_axes": "unspecified", "orientation_order": "wxyz",
        "orientation_semantics": "reference_from_subject",
        "scale_status": "simulator_metric",
        "ground_truth_fields": ["depth", "p", "v", "q"],
        "state_sources": {
            "p": "simulator_odom", "v": "simulator_odom",
            "q": "simulator_odom", "a": "finite_difference",
            "j": "finite_difference"},
        "world_from_sequence": np.eye(4).tolist()}))
    (root / "record.json").write_text(json.dumps({
        "schema": "zero-foundry/sequence", "status": "ok",
        "producer": "scene2data", "sequence_id": "g001_t001",
        "coordinate_domain": "scene:test",
        "frames": frames, "rgb_frames": frames if color else 0,
        "depth_frames": frames, "record_color": bool(color),
        "record_depth": True, "exit_code": 0}))
    return root


class Fixture:
    def __init__(self, root, repeat_id="r1", run_id="run_r1", group_id="2", target_index=1):
        self.root = Path(root)
        self.scene = self.root / "scene"
        self.ref_mesh = self.scene / "output" / "3dgs.collision.glb"
        self.plan = self.root / "plan"
        self.run = self.root / f"experiment/final/runs/{run_id}"
        self.geometry = self.root / "geometry_cases.json"
        write_mesh(self.scene)
        write_plan(self.plan)
        write_collection(self.run, run_id, repeat_id, group_id, target_index)
        write_events(self.run, run_id, (5.0, 1.0, 0.2), (5.1, 1.1, 0.2), target_index)
        write_odom(
            self.run,
            [
                (100.0, 0.0, 0.0, 1.4),
                (104.0, 0.0, 0.0, 0.9),
                (105.0, 0.0, 0.0, 0.75),
                (106.0, 0.0, 0.0, 0.6),
                (108.0, 0.0, 0.0, 0.3),
                (110.0, 0.0, 0.0, 0.2),
                (115.0, 0.0, 0.0, 0.2),
            ],
        )
        (self.run / "run.json").write_text(
            json.dumps({"schema": "zero-foundry/navigation-run-v1", "run_id": run_id}), encoding="utf-8"
        )
        write_geometry(self.geometry, self.run)


class CasePreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_prepare_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def prepare(self, fixture, output_name="case"):
        return self.module.prepare_case(
            fixture.run,
            fixture.scene,
            fixture.geometry,
            self.root / output_name,
            plan_dir=fixture.plan,
        )

    def test_multiple_repeats_of_same_group_keep_distinct_identity(self):
        first = Fixture(self.root / "first", repeat_id="r1", run_id="run_r1")
        second = Fixture(self.root / "second", repeat_id="r2", run_id="run_r2")
        payload = self.prepare(second)
        self.assertEqual(payload["identity"]["repeat_id"], "r2")
        self.assertEqual(payload["identity"]["run_id"], "run_r2")
        self.assertEqual(payload["identity"]["group_id"], "2")
        # r2 的运行不能接受 r1 的几何结果。
        with self.assertRaises(ValueError):
            self.module.prepare_case(
                second.run,
                second.scene,
                first.geometry,
                self.root / "mismatch",
                plan_dir=second.plan,
            )

    def test_multiple_crossings_link_odom_segment_and_task_window(self):
        fixture = Fixture(self.root / "case")
        payload = self.prepare(fixture)
        self.assertEqual(len(payload["crossings"]), 2)
        first, second = payload["crossings"]
        self.assertTrue(first["task_window"]["inside"])
        self.assertEqual(first["task_window"]["phase"], "navigating")
        self.assertEqual(first["odom_segment"]["start_stamp"], 104.0)
        self.assertEqual(second["odom_segment"]["end_stamp"], 108.0)
        self.assertAlmostEqual(first["face"]["normal"][2], 1.0)
        self.assertAlmostEqual(second["face"]["normal"][2], -1.0)
        self.assertEqual(len(payload["probe_regions"]), 2)
        self.assertTrue((self.root / "case" / "case.json").is_file())
        self.assertTrue((self.root / "case" / "local_geometry.ply").is_file())
        self.assertTrue((self.root / "case" / "overlay.png").is_file())

    def test_task_window_marks_crossing_after_reached(self):
        window = self.module.classify_task_window(115.0, 100.0, 110.0)
        self.assertFalse(window["inside"])
        self.assertEqual(window["phase"], "after_task")

    def test_input_manifest_hashes_run_scene_and_plan(self):
        fixture = Fixture(self.root / "case")
        payload = self.prepare(fixture)
        paths = {entry["path"] for entry in payload["inputs"]}
        self.assertTrue(any(path.endswith("odom.csv") for path in paths))
        self.assertTrue(any(path.endswith("3dgs.collision.glb") for path in paths))
        self.assertTrue(any(path.endswith("all_tasks.txt") for path in paths))
        for entry in payload["inputs"]:
            self.assertEqual(len(entry["sha256"]), 64)

    def test_splat_transform_is_recorded_in_case(self):
        fixture = Fixture(self.root / "case", repeat_id="r1", run_id="run_r1")
        geometry = json.loads(fixture.geometry.read_text(encoding="utf-8"))
        geometry["reference_frame"] = "splat-transform"
        fixture.geometry.write_text(json.dumps(geometry), encoding="utf-8")
        payload = self.prepare(fixture)
        transform = np.asarray(payload["reference"]["frame_transform"])
        self.assertTrue(np.allclose(transform, np.diag([-1.0, -1.0, 1.0, 1.0])))

    def test_ambiguous_target_indices_fail(self):
        fixture = Fixture(self.root / "case")
        events_path = fixture.run / "events.jsonl"
        events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
        extra = dict(events[0])
        extra["target_index"] = 2
        events.append(extra)
        events_path.write_text("\n".join(json.dumps(item) for item in events) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.prepare(fixture)

    def test_missing_repeat_identity_fails(self):
        fixture = Fixture(self.root / "case")
        collection = json.loads((fixture.run / "collection.json").read_text(encoding="utf-8"))
        collection.pop("attempt_id")
        (fixture.run / "collection.json").write_text(json.dumps(collection), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.prepare(fixture)


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_prepare_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_published_sample_requires_record_ok(self):
        sample = write_data_sample(self.root / "sample")
        self.assertTrue(self.module._is_published_sample(sample))
        (sample / "record.json").write_text('{"status":"failed"}')
        self.assertFalse(self.module._is_published_sample(sample))

    def test_load_data_rows_reads_trajectory_and_depth(self):
        sample = write_data_sample(self.root / "sample")
        rows = self.module.load_data_rows(sample)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["position"], [1.0, 2.0, 3.0])
        self.assertEqual(rows[0]["quaternion"], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(rows[0]["depth_index"], 0)

    def test_unpublished_sample_has_no_rows(self):
        sample = write_data_sample(self.root / "sample")
        (sample / "record.json").write_text('{"status":"failed"}')
        self.assertEqual(self.module.load_data_rows(sample), [])

    def test_missing_depth_has_no_rows(self):
        sample = write_data_sample(self.root / "sample")
        (sample / "depth.npy").unlink()
        self.assertEqual(self.module.load_data_rows(sample), [])

    def test_unknown_schema_has_no_rows(self):
        sample = write_data_sample(self.root / "sample")
        record_path = sample / "record.json"
        record = json.loads(record_path.read_text())
        record["schema"] = "other/sample-v0"
        record_path.write_text(json.dumps(record))
        self.assertFalse(self.module._is_published_sample(sample))
        self.assertEqual(self.module.load_data_rows(sample), [])

    def test_row_count_mismatch_has_no_rows(self):
        sample = write_data_sample(self.root / "sample", frames=3)
        np.save(sample / "depth.npy",
                np.full((2, 480, 640), 10.0, dtype=np.float32))
        self.assertEqual(self.module.load_data_rows(sample), [])

    def test_npy_sample_rows_and_depth_evidence(self):
        module = load_prepare_module()
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = write_data_sample(Path(tmp) / "sample", frames=2)

            rows = module.load_data_rows(data_dir)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["position"], [1.0, 2.0, 3.0])
            self.assertEqual(rows[0]["quaternion"], [0.0, 0.0, 0.0, 1.0])
            self.assertEqual(rows[0]["depth_index"], 0)

            evidence = module.image_evidence(
                {"stamp": 0.0, "point": [11.0, 2.0, 3.0]}, rows, data_dir)
            self.assertEqual(evidence["status"], "consistent")
            self.assertEqual(evidence["depth_index"], 0)

    def test_point_in_front_maps_to_principal_point(self):
        projected = self.module.project_point(
            np.array([2.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0, 1.0]),
        )
        self.assertEqual(projected["status"], "in_view")
        self.assertAlmostEqual(projected["u"], 320.0)
        self.assertAlmostEqual(projected["v"], 240.0)
        self.assertAlmostEqual(projected["depth_m"], 2.0)

    def test_point_behind_camera_is_not_projectable(self):
        projected = self.module.project_point(
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0, 1.0]),
        )
        self.assertEqual(projected["status"], "behind_camera")

    def test_frame_transform_matches_mesh_loader(self):
        transform = np.asarray(self.module.frame_transform("splat-transform"))
        self.assertTrue(np.allclose(transform, np.diag([-1.0, -1.0, 1.0, 1.0])))
        identity = np.asarray(self.module.frame_transform("world"))
        self.assertTrue(np.allclose(identity, np.eye(4)))


if __name__ == "__main__":
    unittest.main()
