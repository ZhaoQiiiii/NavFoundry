import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from wam_dataset.build import build_dataset  # noqa: E402
from wam_dataset.contract import load_batch, validate_dataset  # noqa: E402
from wam_dataset.trajectory import fit_action, previous_condition  # noqa: E402
from wam_recorder import WamRecorder  # noqa: E402

H = 96
W = 160
T = 1.6


def bernstein_basis(u, degree):
    from math import comb
    return np.stack([
        comb(degree, k) * (u ** k) * ((1.0 - u) ** (degree - k))
        for k in range(degree + 1)
    ], axis=1)


def eval_bernstein(ctrl, times):
    u = np.asarray(times, dtype=np.float64) / T
    coeffs = np.asarray(ctrl, dtype=np.float64)
    degree = coeffs.shape[0] - 1
    values = []
    for _ in range(4):
        values.append(bernstein_basis(u, degree) @ coeffs)
        coeffs = (degree / T) * (coeffs[1:] - coeffs[:-1])
        degree -= 1
    return values  # p, v, a, j


def pvaj(ctrl, times):
    p, v, a, j = eval_bernstein(ctrl, times)
    return np.concatenate([p, v, a, j], axis=1)


def write_depth(path, value=5000):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((H, W), value, dtype=np.uint16)).save(path)


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.ctrl = np.array([
            [index * 0.4, -index * 0.2, 0.1 * index] for index in range(8)
        ], dtype=np.float64)
        self.times = np.arange(49) / 30.0
        self.pvaj = pvaj(self.ctrl, self.times)
        v0 = (7.0 / T) * (self.ctrl[1] - self.ctrl[0])
        a0 = (42.0 / (T * T)) * (
            self.ctrl[2] - 2.0 * self.ctrl[1] + self.ctrl[0])
        self.init_pva = np.concatenate([self.ctrl[0], v0, a0])

    def test_recover_known_bernstein(self):
        result = fit_action(self.times, self.pvaj, self.init_pva, {})
        self.assertTrue(result["valid"])
        np.testing.assert_allclose(result["ctrl"], self.ctrl, atol=1e-5)
        self.assertLessEqual(result["errors"]["position_max"], 1e-5)

    def test_constrained_initial_pva(self):
        result = fit_action(self.times, self.pvaj, self.init_pva, {})
        ctrl = result["ctrl"]
        np.testing.assert_allclose(ctrl[0], self.init_pva[0:3], atol=1e-9)
        np.testing.assert_allclose(
            ctrl[1], ctrl[0] + (T / 7.0) * self.init_pva[3:6], atol=1e-9)
        np.testing.assert_allclose(
            ctrl[2], 2 * ctrl[1] - ctrl[0]
            + (T * T / 42.0) * self.init_pva[6:9], atol=1e-9)

    def test_reject_fit_over_limits(self):
        noisy = np.zeros_like(self.pvaj)
        noisy[:, 0] = np.where(np.arange(len(noisy)) % 2, 1.0, -1.0)
        result = fit_action(self.times, noisy, self.init_pva, {})
        self.assertFalse(result["valid"])
        self.assertGreater(result["errors"]["position_max"], 0.05)

    def test_endpoint_included(self):
        times = np.arange(48) / 30.0  # last point is 47/30, not 1.6
        result = fit_action(times, pvaj(self.ctrl, times), self.init_pva, {})
        self.assertTrue(result["valid"])
        self.assertAlmostEqual(result["endpoint_time"], T)
        expected = eval_bernstein(self.ctrl, [T])[0][0]
        np.testing.assert_allclose(
            result["endpoint_position"], expected, atol=1e-5)

    def test_missing_previous_valid_current_action(self):
        result = previous_condition(
            [], None, {"position": [0.0, 0.0, 0.0],
                       "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}, {})
        self.assertFalse(result["available"])
        np.testing.assert_allclose(result["ctrl"], 0.0)
        action = fit_action(self.times, self.pvaj, self.init_pva, {})
        self.assertTrue(action["valid"])

    def test_previous_has_no_future_leakage(self):
        left = np.array([
            [-index * 0.2, 0.0, 0.0] for index in range(8)
        ], dtype=np.float64)
        right = left + np.array([5.0, 0.0, 0.0])
        plan_a = {
            "event": "plan", "time_s": 0.0, "start_time_s": 0.2,
            "details": {"plan_id": "a", "ctrl_world": left.tolist()},
        }
        plan_b = {
            "event": "plan", "time_s": 0.4, "start_time_s": 0.6,
            "details": {"plan_id": "b", "ctrl_world": right.tolist()},
        }
        anchor = {"position": [0.0, 0.0, 0.0],
                  "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
        first = previous_condition([plan_a, plan_b], 0.2, anchor, {})
        changed = previous_condition(
            [plan_a, dict(plan_b, details={
                "plan_id": "b", "ctrl_world": (right * 3).tolist()})],
            0.2, anchor, {})
        self.assertTrue(first["available"])
        np.testing.assert_allclose(first["ctrl"], left, atol=1e-9)
        np.testing.assert_allclose(first["ctrl"], changed["ctrl"], atol=1e-9)

        moved = {"position": [1.0, 0.0, 0.0],
                 "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
        transformed = previous_condition([plan_a, plan_b], 0.2, moved, {})
        np.testing.assert_allclose(
            transformed["ctrl"], left - np.array([1.0, 0.0, 0.0]), atol=1e-9)

    def test_heartbeat_ignored(self):
        ctrl = np.array([
            [index * 0.1, 0.0, 0.0] for index in range(8)
        ], dtype=np.float64)
        heartbeat = {
            "event": "plan", "time_s": 0.1, "start_time_s": 0.2,
            "details": {"heartbeat": True, "ctrl_world":
                        (ctrl + 100.0).tolist()},
        }
        plan = {
            "event": "plan", "time_s": 0.0, "start_time_s": 0.2,
            "details": {"plan_id": "p", "ctrl_world": ctrl.tolist()},
        }
        anchor = {"position": [0.0, 0.0, 0.0],
                  "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
        result = previous_condition([plan, heartbeat], 0.2, anchor, {})
        self.assertTrue(result["available"])
        np.testing.assert_allclose(result["ctrl"], ctrl, atol=1e-9)
        only_heartbeat = previous_condition([heartbeat], 0.2, anchor, {})
        self.assertFalse(only_heartbeat["available"])


    def test_previous_rejects_stale_plan(self):
        ctrl = np.array([
            [index * 0.1, 0.0, 0.0] for index in range(8)
        ], dtype=np.float64)
        stale = {
            "event": "plan", "time_s": 0.0, "start_time_s": 0.0,
            "details": {"plan_id": "stale", "ctrl_world": ctrl.tolist()},
        }
        anchor = {"position": [0.0, 0.0, 0.0],
                  "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
        result = previous_condition([stale], 0.8, anchor, {})
        self.assertFalse(result["available"])


class Phase2BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.source = Path(self.tmp.name) / "source"
        self.output = Path(self.tmp.name) / "wam"
        self.source.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def make_recording(self, times, positions, velocities, plan_events):
        rec_dir = self.source / "rec_phase2"
        rec = WamRecorder(rec_dir, {
            "record_identity": {"scene": "scene_p2"},
            "camera": {"source": "test"},
            "v_cmd_mps": 6.0,
            "phases": [1, 2],
        })
        rec.write_event({
            "event": "goal",
            "stamp_ns": 0,
            "details": {
                "goal_id": "g0",
                "source": "raw",
                "position": [10.0, 0.0, 0.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "orientation_order": "xyzw",
            },
        })
        for index, stamp in enumerate(times):
            depth_rel = "depth_images/front/depth_camera0_%05d.png" % index
            rgb_rel = "images/front/camera0_%05d.jpg" % index
            write_depth(rec_dir / depth_rel)
            (rec_dir / rgb_rel).parent.mkdir(parents=True, exist_ok=True)
            (rec_dir / rgb_rel).write_bytes(b"rgb")
            rec.write_frame({
                "frame_id": index,
                "rgb": rgb_rel,
                "depth": depth_rel,
                "rgb_stamp_ns": int(round(stamp * 1e9)),
                "depth_stamp_ns": int(round(stamp * 1e9)),
                "state_stamp_ns": int(round(stamp * 1e9)),
                "render_pose_stamp_ns": int(round(stamp * 1e9)),
                "render_pose_id": "pose_%d" % index,
                "state_source": "odom",
                "render_state_source": "render_pose",
                "render_pose_verified": True,
                "position": positions[index],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "orientation_order": "xyzw",
                "velocity": velocities[index],
                "acceleration": [0.0, 0.0, 0.0],
                "jerk": [0.0, 0.0, 0.0],
                "valid": True,
                "sync_error_ns": 0,
            })
        for event in plan_events:
            rec.write_event(event)
        rec.close({"state": "closed"})
        return rec_dir

    def executed_recording(self):
        times = [index / 30.0 for index in range(49)]
        positions = [[2.0 * stamp, 0.0, 0.0] for stamp in times]
        velocities = [[2.0, 0.0, 0.0] for _ in times]
        left = np.array([
            [-index * 0.4, 0.0, 0.0] for index in range(8)
        ], dtype=np.float64)
        events = [{
            "event": "plan",
            "stamp_ns": 0,
            "details": {
                "plan_id": "left",
                "trajectory_id": 1,
                "ctrl_world": left.tolist(),
            },
        }]
        return self.make_recording(times, positions, velocities, events)

    def test_replan_uses_executed_future(self):
        self.executed_recording()
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0})
        self.assertGreater(result["phase1_samples"], 0)
        self.assertGreater(result["phase2_samples"], 0)
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        self.assertTrue(manifest["phases"]["2"])
        clip = manifest["clips"][0]
        phase2 = np.load(export / clip["phase2_samples"])
        samples = np.load(export / clip["samples"])
        phase2_index = phase2["sample_indices"][0]
        state_goal = samples["state_goal"][phase2_index]
        constrained = np.stack([
            state_goal[0:3],
            state_goal[0:3] + (T / 7.0) * state_goal[3:6],
            2 * (state_goal[0:3] + (T / 7.0) * state_goal[3:6])
            - state_goal[0:3] + (T * T / 42.0) * state_goal[6:9],
        ])
        ctrl = np.concatenate([constrained, phase2["action_free"][0]])
        endpoint = eval_bernstein(ctrl, [T])[0][0]
        self.assertGreater(endpoint[0], 1.0)

    def test_missing_command_rejects_phase2(self):
        self.executed_recording()
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": None})
        self.assertGreater(result["phase1_samples"], 0)
        self.assertEqual(result["phase2_samples"], 0)
        self.assertTrue(result.get("phase2_unavailable"))
        manifest = validate_dataset(Path(result["output_dir"]))
        self.assertFalse(manifest["phases"]["2"])

    def test_phase2_reader_join(self):
        self.executed_recording()
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0})
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        clip = manifest["clips"][0]
        batch = load_batch(export, clip["clip_id"], [0], phase=2)
        self.assertEqual(batch["action_free"].shape, (1, 5, 3))
        self.assertEqual(batch["prev_ctrl"].shape, (1, 8, 3))
        self.assertEqual(batch["prev_available"].shape, (1,))

    def test_phase2_requires_exact_render_pose_stamp(self):
        rec_dir = self.executed_recording()
        path = rec_dir / "frames.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()
                if line.strip()]
        for row in rows:
            row["render_pose_stamp_ns"] = row["state_stamp_ns"] + 1
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertTrue(result["phase2_unavailable"])

    def test_export_v_cmd_must_match_recording(self):
        rec_dir = self.executed_recording()
        path = rec_dir / "recording.json"
        manifest = json.loads(path.read_text())
        manifest["metadata"]["v_cmd_mps"] = 1.0
        path.write_text(json.dumps(manifest))
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertTrue(result["phase2_unavailable"])

    def test_action_fit_uses_all_executed_frames(self):
        times = [index / 30.0 for index in range(49)]
        positions = []
        for index, stamp in enumerate(times):
            offset = 0.5 if index % 2 else 0.0
            positions.append([2.0 * stamp, offset, 0.0])
        velocities = [[2.0, 0.0, 0.0] for _ in times]
        self.make_recording(times, positions, velocities, [])
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0})
        self.assertGreater(result["phase1_samples"], 0)
        self.assertEqual(result["phase2_samples"], 0)
        self.assertGreater(
            result["rejected"].get("phase2_fit_over_limits", 0), 0)


if __name__ == "__main__":
    unittest.main()
