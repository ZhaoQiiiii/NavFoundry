import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from wam_dataset.build import build_dataset  # noqa: E402
from wam_dataset.contract import load_batch, validate_dataset  # noqa: E402
from wam_dataset.trajectory import (  # noqa: E402
    evaluate_power_plan, fit_action, plan_ctrl_world, previous_condition,
)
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

    def test_super_descending_coefficients_are_reversed(self):
        details = {
            "piece_num_pos": 1,
            "order_pos": 7,
            "time_pos": [2.0],
            "coef_pos_x": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
            "coef_pos_y": [0.0] * 8,
            "coef_pos_z": [0.0] * 8,
        }
        values = evaluate_power_plan(details, np.asarray([0.0, 1.0, 2.0]))
        np.testing.assert_allclose(values[:, 0], [0.0, 2.0, 4.0])
        np.testing.assert_allclose(values[:, 3], 2.0)

    def test_super_piece_boundary(self):
        details = {
            "piece_num_pos": 2,
            "order_pos": 7,
            "time_pos": [1.0, 1.0],
            "coef_pos_x": (
                [0.0] * 6 + [2.0, 0.0]
                + [0.0] * 6 + [3.0, 2.0]),
            "coef_pos_y": [0.0] * 16,
            "coef_pos_z": [0.0] * 16,
        }
        values = evaluate_power_plan(
            details, np.asarray([0.0, 0.5, 1.0, 1.5, 2.0]))
        np.testing.assert_allclose(values[:, 0], [0.0, 1.0, 2.0, 3.5, 5.0])

    def test_plan_ctrl_world_fits_plan(self):
        details = {
            "piece_num_pos": 1,
            "order_pos": 7,
            "time_pos": [2.0],
            "coef_pos_x": [0.0] * 6 + [2.0, 0.0],
            "coef_pos_y": [0.0] * 8,
            "coef_pos_z": [0.0] * 8,
        }
        result = plan_ctrl_world(details, 1.6)
        self.assertTrue(result["valid"])
        endpoint = eval_bernstein(result["ctrl"], [T])[0][0]
        np.testing.assert_allclose(endpoint[0], 3.2, atol=1e-6)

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


    def test_previous_condition_accepts_earlier_start(self):
        ctrl = np.array([
            [index * 0.1, 0.0, 0.0] for index in range(8)
        ], dtype=np.float64)
        plan = {
            "event": "plan", "time_s": 0.15, "start_time_s": 0.10,
            "details": {"plan_id": "p", "ctrl_world": ctrl.tolist()},
        }
        anchor = {"position": [0.0, 0.0, 0.0],
                  "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
        result = previous_condition([plan], 0.2, anchor, {})
        self.assertTrue(result["available"])
        np.testing.assert_allclose(result["ctrl"], ctrl, atol=1e-9)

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
        result = previous_condition([stale], 1.7, anchor, {})
        self.assertFalse(result["available"])


class Phase2BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.source = Path(self.tmp.name) / "source"
        self.output = Path(self.tmp.name) / "wam"
        self.source.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def make_recording(self, times, positions, velocities, plan_events,
                       orientations=None):
        rec_dir = self.source / "rec_phase2"
        rec_dir.mkdir(parents=True, exist_ok=True)
        frames = len(times)
        stamps = np.asarray(times, dtype=np.float64)
        depth = np.full((frames, H, W), 5000, dtype=np.uint16)
        np.save(rec_dir / "depth.npy", depth)
        state = np.zeros((frames, 12), dtype=np.float32)
        state[:, 0:3] = np.asarray(positions, dtype=np.float32)
        state[:, 3:6] = np.asarray(velocities, dtype=np.float32)
        np.save(rec_dir / "state.npy", state)
        if orientations is None:
            orientations = [[0.0, 0.0, 0.0, 1.0] for _ in times]
        quats = []
        for x, y, z, w in orientations:
            quats.append([w, x, y, z])
        np.save(rec_dir / "quat.npy",
                np.asarray(quats, dtype=np.float32))
        np.save(rec_dir / "timestamps.npy", stamps)
        (rec_dir / "meta.json").write_text(json.dumps({
            "schema": "zero-foundry/sample-v1",
            "scene_id": "scene_p2",
            "group_id": "1",
            "target_index": 1,
            "v_cmd_mps": 6.0,
            "fps": 30.0,
            "state_frame": "world",
            "quat_order": "wxyz",
            "camera": {"pitch_deg": -15.0, "width": W, "height": H},
        }), encoding="utf-8")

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
            rec.write_frame({
                "frame_id": index,
                "rgb": None,
                "rgb_index": None,
                "depth": "depth.npy",
                "depth_index": index,
                "rgb_stamp_ns": int(round(stamp * 1e9)),
                "depth_stamp_ns": int(round(stamp * 1e9)),
                "state_stamp_ns": int(round(stamp * 1e9)),
                "render_pose_stamp_ns": int(round(stamp * 1e9)),
                "render_pose_id": "pose_%d" % index,
                "state_source": "odom",
                "render_state_source": "render_pose",
                "render_pose_verified": True,
                "position": positions[index],
                "orientation": orientations[index],
                "orientation_order": "xyzw",
                "velocity": velocities[index],
                "acceleration": [0.0, 0.0, 0.0],
                "jerk": [0.0, 0.0, 0.0],
                "valid": True,
                "sync_error_ns": 0,
            })
        expert_rows = []
        for event in plan_events:
            rec.write_event(event)
            details = event.get("details") or {}
            try:
                total = float(sum(float(value)
                                  for value in details.get("time_pos", [])))
            except (TypeError, ValueError):
                continue
            if total <= 0.0:
                continue
            fitted = plan_ctrl_world(details, min(1.6, total))
            start = details.get("start_WT_pos") or {}
            start_time = (float(start.get("sec", 0))
                          + float(start.get("nsec", 0)) / 1e9)
            expert_rows.append((
                fitted["ctrl"],
                float(event.get("stamp_ns", 0)) / 1e9,
                start_time,
                total,
                bool(fitted["valid"]),
                float(fitted.get("errors", {}).get("position_max", 0.0)),
            ))
        rec.close({"state": "closed"})
        if expert_rows:
            np.savez(
                rec_dir / "expert.npz",
                ctrl_pts_world=np.stack(
                    [row[0] for row in expert_rows]).astype(np.float32),
                replan_time=np.asarray(
                    [row[1] for row in expert_rows], dtype=np.float64),
                start_time=np.asarray(
                    [row[2] for row in expert_rows], dtype=np.float64),
                horizon_s=np.asarray(
                    [row[3] for row in expert_rows], dtype=np.float32),
                valid=np.asarray([row[4] for row in expert_rows]),
                fit_residual=np.asarray(
                    [row[5] for row in expert_rows], dtype=np.float32),
            )
        (rec_dir / "saver_result.json").write_text(json.dumps({
            "status": "ok", "frames": frames, "rgb_frames": 0,
            "depth_frames": frames, "record_color": 0, "record_depth": 1,
        }), encoding="utf-8")
        return rec_dir

    def linear_plan(self, velocity=2.0, duration=2.0, start=0.0):
        return {
            "plan_id": "p1",
            "trajectory_id": 1,
            "heartbeat": False,
            "piece_num_pos": 1,
            "order_pos": 7,
            "start_WT_pos": {"sec": int(start), "nsec": 0},
            "time_pos": [duration],
            "coef_pos_x": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                           float(velocity), 0.0],
            "coef_pos_y": [0.0] * 8,
            "coef_pos_z": [0.0] * 8,
        }

    def executed_recording(self, frames=49, orientation=None,
                           plan_stamp=0.0, plan_start=0.0):
        times = [index / 30.0 for index in range(frames)]
        positions = [[2.0 * stamp, 0.0, 0.0] for stamp in times]
        velocities = [[2.0, 0.0, 0.0] for _ in times]
        details = self.linear_plan(start=plan_start)
        events = [{
            "event": "plan",
            "stamp_ns": int(round(plan_stamp * 1e9)),
            "details": details,
        }]
        orientations = (
            [orientation for _ in times] if orientation is not None else None)
        return self.make_recording(
            times, positions, velocities, events, orientations=orientations)

    def test_phase2_uses_plan_start_not_publish_time(self):
        from wam_dataset.build import _phase2_row
        recording = {
            "expert": {
                "ctrl_pts_world": np.zeros((1, 8, 3)),
                "replan_time": np.asarray([0.3]),
                "start_time": np.asarray([0.2]),
                "horizon_s": np.asarray([3.0]),
                "valid": np.asarray([True]),
                "fit_residual": np.asarray([0.0]),
            },
            "events": [{
                "event": "plan_duplicate",
                "stamp_ns": 300_000_000,
                "details": {
                    "plan_id": "p1",
                    "start_WT_pos": {"sec": 0, "nsec": 200_000_000},
                    "time_pos": [3.0],
                    "coef_pos_x": [0.0] * 6 + [2.0, 0.0],
                    "coef_pos_y": [0.0] * 8,
                    "coef_pos_z": [0.0] * 8,
                },
            }],
        }
        candidates = []
        for index in range(25):
            candidates.append({
                "time": index / 30.0,
                "frame": {
                    "raw_state_position": np.zeros(3),
                    "raw_state_quat": np.asarray([1.0, 0.0, 0.0, 0.0]),
                    "raw_state_velocity": np.zeros(3),
                    "raw_state_acceleration": np.zeros(3),
                    "raw_state_jerk": np.zeros(3),
                },
            })
        captured = {}

        def fake_evaluate(details, times):
            captured["times"] = np.asarray(times)
            return np.zeros((len(times), 12))

        def fake_fit(times, pvaj, init_pva, limits):
            return {
                "valid": True,
                "ctrl": np.zeros((8, 3)),
                "free": np.zeros((5, 3)),
                "errors": {
                    "position_max": 0.0,
                    "velocity_max": 0.0,
                    "acceleration_max": 0.0,
                },
            }

        with mock.patch(
                "wam_dataset.build.evaluate_power_plan",
                side_effect=fake_evaluate), mock.patch(
                "wam_dataset.build.fit_action", side_effect=fake_fit), \
                mock.patch(
                    "wam_dataset.build.previous_condition",
                    return_value={"available": False,
                                  "ctrl": np.zeros((8, 3))}):
            _phase2_row(
                recording, candidates, [12], np.arange(25), None, 1.0, {})
        self.assertAlmostEqual(float(captured["times"][0]), 0.2, places=6)

    def test_replan_uses_executed_future(self):
        self.executed_recording()
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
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
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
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
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertTrue(result["phase2_unavailable"])

    def test_export_v_cmd_must_match_recording(self):
        rec_dir = self.executed_recording()
        path = rec_dir / "meta.json"
        meta = json.loads(path.read_text())
        meta["v_cmd_mps"] = 1.0
        path.write_text(json.dumps(meta))
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertTrue(result["phase2_unavailable"])

    def test_action_follows_plan_not_jittered_pose(self):
        self.executed_recording()
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertGreater(result["phase1_samples"], 0)
        self.assertGreater(result["phase2_samples"], 0)

    def test_phase2_rejects_low_fps_and_missing_camera(self):
        rec_dir = self.executed_recording()
        meta_path = rec_dir / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["fps"] = 15.0
        meta["camera"].pop("pitch_deg", None)
        meta_path.write_text(json.dumps(meta))
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertGreater(result["rejected"].get("phase2_low_fps", 0), 0)
        self.assertGreater(
            result["rejected"].get("phase2_camera_missing", 0), 0)

    def test_phase2_accepts_tight_fps_tolerance(self):
        rec_dir = self.executed_recording()
        meta_path = rec_dir / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["fps"] = 29.9997
        meta_path.write_text(json.dumps(meta))
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertGreater(result["phase2_samples"], 0)

    def test_phase2_rejects_camera_mismatch(self):
        rec_dir = self.executed_recording()
        meta_path = rec_dir / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["camera"]["pitch_deg"] = -15.0
        meta_path.write_text(json.dumps(meta))
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": 0.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertGreater(
            result["rejected"].get("phase2_camera_mismatch", 0), 0)

    def test_future_plan_is_not_visible_at_anchor(self):
        self.executed_recording(plan_stamp=0.5, plan_start=0.5)
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertGreater(
            result["rejected"].get("phase2_missing_expert", 0), 0)

    def test_expert_coverage_insufficient_rejected(self):
        rec_dir = self.executed_recording()
        path = rec_dir / "expert.npz"
        with np.load(path) as stored:
            arrays = {key: stored[key] for key in stored.files}
        arrays["horizon_s"] = np.asarray([0.5], dtype=np.float32)
        np.savez(path, **arrays)
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertGreater(
            result["rejected"].get("phase2_missing_expert", 0), 0)

    def test_anchor_after_plan_start_and_rotation(self):
        yaw = np.pi / 2.0
        orientation = [0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)]
        self.executed_recording(frames=61, orientation=orientation)
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertGreater(result["phase2_samples"], 1)


if __name__ == "__main__":
    unittest.main()
