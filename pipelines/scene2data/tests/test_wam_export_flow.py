import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))
sys.path.insert(0, str(ROOT / "tools" / "batch_collection"))

from wam_dataset.build import build_dataset, main as build_main  # noqa: E402
from wam_dataset.contract import validate_dataset  # noqa: E402
from wam_dataset.trajectory import plan_ctrl_world  # noqa: E402
from wam_recorder import WamRecorder  # noqa: E402

H = 96
W = 160

MINIMAL = """
profile: zero-foundry-collection
container:
  name: zero-foundry
  image: zero-foundry:scene2data-legacy
  renderer_image: robokit:latest
  visualization_mode: "off"
paths:
  datasets_dir: {datasets_dir}
  data_output_dir: ""
dataset:
  name: InteriorGS
  target_scene: ""
  target_type: point
preprocess:
  denoise:
    max_size: 3.0
    min_opacity: 0.1
    sor_neighbors: 20
    sor_std_ratio: 2.0
collection:
  max_scenes: 10
  lidar_render_enabled: true
task:
  groups: 2
  targets: 3
wam_export:
  enabled: true
  phases: {phases}
  v_cmd_mps: {v_cmd}
  camera_pitch_deg: -15.0
  output_dir: ""
"""


def make_recording(source, name="rec", frames=49, closed=True,
                   render_verified=True, with_plan=False,
                   with_rgb=True, fps=30.0, pitch=-15.0,
                   plan_velocity=0.0,
                   positions=None, velocities=None,
                   accelerations=None, jerks=None):
    rec_dir = source / name
    rec_dir.mkdir(parents=True, exist_ok=True)
    stamps = np.asarray(
        [index / 30.0 for index in range(frames)], dtype=np.float64)
    if positions is None:
        positions = [[0.0, 0.0, 0.0] for _ in range(frames)]
    if velocities is None:
        velocities = [[0.0, 0.0, 0.0] for _ in range(frames)]
    if accelerations is None:
        accelerations = [[0.0, 0.0, 0.0] for _ in range(frames)]
    if jerks is None:
        jerks = [[0.0, 0.0, 0.0] for _ in range(frames)]

    depth = np.full((frames, H, W), 5000, dtype=np.uint16)
    np.save(rec_dir / "depth.npy", depth)
    if with_rgb:
        np.save(rec_dir / "rgb.npy",
                np.zeros((frames, H, W, 3), dtype=np.uint8))
    state = np.zeros((frames, 12), dtype=np.float32)
    state[:, 0:3] = np.asarray(positions, dtype=np.float32)
    state[:, 3:6] = np.asarray(velocities, dtype=np.float32)
    state[:, 6:9] = np.asarray(accelerations, dtype=np.float32)
    state[:, 9:12] = np.asarray(jerks, dtype=np.float32)
    np.save(rec_dir / "state.npy", state)
    np.save(rec_dir / "quat.npy",
            np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (frames, 1)))
    np.save(rec_dir / "timestamps.npy", stamps)
    camera = {
        "K": [618.6, 0.0, 320.0, 0.0, 618.6, 240.0, 0.0, 0.0, 1.0],
        "D": [], "R": [], "P": [],
        "width": 640, "height": 480,
    }
    if pitch is not None:
        camera["pitch_deg"] = pitch
    (rec_dir / "meta.json").write_text(json.dumps({
        "schema": "zero-foundry/sample-v1",
        "scene_id": "scene_a",
        "group_id": "1",
        "target_index": 1,
        "v_cmd_mps": 6.0,
        "fps": fps,
        "state_frame": "world",
        "quat_order": "wxyz",
        "camera": camera,
    }), encoding="utf-8")

    rec = WamRecorder(rec_dir, {
        "record_identity": {"scene": "scene_a"},
        "camera": {"source": "test"},
        "v_cmd_mps": 6.0,
        "phases": [1],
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
    for index in range(frames):
        stamp_ns = int(round(stamps[index] * 1e9))
        rec.write_frame({
            "frame_id": index,
            "rgb": "rgb.npy" if with_rgb else None,
            "rgb_index": index if with_rgb else None,
            "depth": "depth.npy",
            "depth_index": index,
            "rgb_stamp_ns": stamp_ns,
            "depth_stamp_ns": stamp_ns,
            "state_stamp_ns": stamp_ns,
            "render_pose_stamp_ns": stamp_ns,
            "render_pose_id": "pose_%d" % index,
            "state_source": "odom",
            "render_state_source": "render_pose",
            "render_pose_verified": render_verified,
            "position": list(positions[index]),
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "orientation_order": "xyzw",
            "velocity": list(velocities[index]),
            "acceleration": list(accelerations[index]),
            "jerk": list(jerks[index]),
            "valid": True,
            "sync_error_ns": 0,
        })
    if with_plan:
        duration = max(2.0, float(stamps[-1]) + 0.4)
        details = {
            "plan_id": "p1",
            "trajectory_id": 1,
            "heartbeat": False,
            "piece_num_pos": 1,
            "order_pos": 7,
            "start_WT_pos": {"sec": 0, "nsec": 0},
            "time_pos": [duration],
            "coef_pos_x": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                           float(plan_velocity), 0.0],
            "coef_pos_y": [0.0] * 8,
            "coef_pos_z": [0.0] * 8,
        }
        rec.write_event({
            "event": "plan",
            "stamp_ns": 0,
            "details": details,
        })
        fitted = plan_ctrl_world(details, 1.6)
        np.savez(
            rec_dir / "expert.npz",
            ctrl_pts_world=fitted["ctrl"][None, :, :].astype(np.float32),
            replan_time=np.asarray([0.0], dtype=np.float64),
            start_time=np.asarray([0.0], dtype=np.float64),
            horizon_s=np.asarray([duration], dtype=np.float32),
            valid=np.asarray([True]),
            fit_residual=np.asarray(
                [fitted["errors"].get("position_max", 0.0)],
                dtype=np.float32),
        )
    rec.close({"state": "closed" if closed else "open"})
    if not closed:
        manifest = json.loads((rec_dir / "recording.json").read_text())
        manifest["closed"] = False
        manifest["status"] = {"state": "open"}
        (rec_dir / "recording.json").write_text(json.dumps(manifest))
    (rec_dir / "saver_result.json").write_text(json.dumps({
        "status": "ok",
        "frames": frames,
        "rgb_frames": frames if with_rgb else 0,
        "depth_frames": frames,
        "record_color": 1 if with_rgb else 0,
        "record_depth": 1,
    }), encoding="utf-8")
    return rec_dir


class ExportFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "wam"

    def tearDown(self):
        self.tmp.cleanup()

    def write_config(self, phases="[1]", v_cmd="null"):
        path = self.root / "config.yaml"
        path.write_text(MINIMAL.format(
            datasets_dir=str(self.root), phases=phases, v_cmd=v_cmd))
        return path

    def run_script(self, config, source=None, output=None):
        return subprocess.run([
            "bash", str(ROOT / "runtime" / "utils" / "build_wam_dataset.sh"),
            "--config", str(config),
            "--source", str(source or self.source),
            "--output", str(output or self.output),
        ], capture_output=True, text=True)

    def parse_result(self, proc):
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertTrue(lines, proc.stderr)
        return json.loads(lines[-1])

    def test_export_after_archive_closed(self):
        make_recording(self.source)
        proc = self.run_script(self.write_config())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = self.parse_result(proc)
        self.assertEqual(result["export_status"], "ok")
        self.assertEqual(result["raw_collection_status"], "ok")
        self.assertGreater(result["phase1_samples"], 0)
        self.assertEqual(result["phase2_samples"], 0)
        self.assertIn("reasons", result)
        manifest = validate_dataset(Path(result["output_dir"]))
        self.assertFalse(manifest["phases"]["2"])

    def test_depth_only_recording_exports(self):
        make_recording(self.source, with_rgb=False)
        proc = self.run_script(self.write_config())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = self.parse_result(proc)
        self.assertEqual(result["export_status"], "ok")
        self.assertGreater(result["phase1_samples"], 0)
        manifest = validate_dataset(Path(result["output_dir"]))
        self.assertFalse(manifest["phases"]["2"])

    def test_export_failure_preserves_raw(self):
        rec_dir = make_recording(self.source, closed=False)
        before = {
            path.name: path.read_bytes()
            for path in rec_dir.iterdir() if path.is_file()
        }
        proc = self.run_script(self.write_config())
        self.assertNotEqual(proc.returncode, 0)
        after = {
            path.name: path.read_bytes()
            for path in rec_dir.iterdir() if path.is_file()
        }
        self.assertEqual(before, after)

    def test_retry_without_recollection(self):
        make_recording(self.source)
        config = self.write_config()
        first = self.run_script(config)
        self.assertEqual(first.returncode, 0, first.stderr)
        first_result = self.parse_result(first)
        second = self.run_script(config)
        self.assertEqual(second.returncode, 0, second.stderr)
        second_result = self.parse_result(second)
        self.assertEqual(first_result["export_id"], second_result["export_id"])
        self.assertTrue(second_result["reused"])

    def test_no_publish_on_partial_write(self):
        make_recording(self.source)
        with mock.patch("wam_dataset.build.np.save",
                        side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                build_dataset(
                    self.source, self.output,
                    {"phases": [1], "v_cmd_mps": None})
        self.assertFalse(self.output.exists()) if not self.output.exists() else None
        if self.output.exists():
            self.assertEqual(list(self.output.glob("exp_*")), [])

    def test_two_tables_share_depth(self):
        make_recording(self.source, with_plan=True)
        proc = self.run_script(self.write_config(
            phases="[1, 2]", v_cmd="6.0"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = self.parse_result(proc)
        self.assertGreater(result["phase2_samples"], 0)
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        clip = manifest["clips"][0]
        self.assertIn("phase2_samples", clip)
        depth_path = export / clip["depth"]
        self.assertTrue(depth_path.is_file())
        samples = np.load(export / clip["samples"])
        phase2 = np.load(export / clip["phase2_samples"])
        for key in ("fit_position_error", "fit_velocity_error",
                    "fit_acceleration_error"):
            self.assertIn(key, phase2.files)
            values = phase2[key]
            self.assertEqual(values.dtype, np.float32)
            self.assertEqual(values.shape, (len(phase2["sample_indices"]),))
            self.assertTrue(np.all(np.isfinite(values)))
            self.assertTrue(np.all(values >= 0.0))
        self.assertEqual(
            len(list(export.glob("clips/*/depth.npy"))), 1)
        self.assertLess(
            int(samples["frame_indices"].max()),
            int(np.load(depth_path, mmap_mode="r").shape[0]))
        self.assertTrue(np.all(phase2["sample_indices"] < len(samples["sample_ids"])))

    def test_phase2_fit_errors_match_fit_action(self):
        times = [index / 30.0 for index in range(49)]
        t = np.asarray(times)
        zero = np.zeros_like(t)
        positions = np.stack(
            [2.0 * t + 1e-4 * t ** 8, zero, zero], axis=1)
        velocities = np.stack(
            [2.0 + 8e-4 * t ** 7, zero, zero], axis=1)
        accelerations = np.stack(
            [56e-4 * t ** 6, zero, zero], axis=1)
        jerks = np.stack(
            [336e-4 * t ** 5, zero, zero], axis=1)
        make_recording(
            self.source, frames=49, with_plan=True,
            plan_velocity=2.0, positions=positions,
            velocities=velocities, accelerations=accelerations,
            jerks=jerks)
        from wam_dataset import build as build_module
        real_fit = build_module.fit_action
        recorded = []

        def wrapped(*args, **kwargs):
            result = real_fit(*args, **kwargs)
            if result.get("valid"):
                recorded.append(dict(result["errors"]))
            return result

        with mock.patch(
                "wam_dataset.build.fit_action", side_effect=wrapped):
            result = build_dataset(
                self.source, self.output,
                {"phases": [1, 2], "v_cmd_mps": 6.0,
                 "camera_pitch_deg": -15.0})
        self.assertGreater(result["phase2_samples"], 0)
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        phase2 = np.load(export / manifest["clips"][0]["phase2_samples"])
        self.assertEqual(len(recorded), len(phase2["sample_indices"]))
        for index, errors in enumerate(recorded):
            self.assertAlmostEqual(
                float(phase2["fit_position_error"][index]),
                errors["position_max"], delta=1e-6)
            self.assertAlmostEqual(
                float(phase2["fit_velocity_error"][index]),
                errors["velocity_max"], delta=1e-6)
            self.assertAlmostEqual(
                float(phase2["fit_acceleration_error"][index]),
                errors["acceleration_max"], delta=1e-6)
        self.assertTrue(np.all(phase2["fit_position_error"] >= 0.0))

    def test_phase2_invalid_fit_errors_rejected(self):
        make_recording(self.source, with_plan=True)
        from wam_dataset import build as build_module
        real_fit = build_module.fit_action

        def broken(*args, **kwargs):
            result = real_fit(*args, **kwargs)
            if result.get("valid"):
                result = dict(result)
                result["errors"] = {
                    "position_max": float("nan"),
                    "velocity_max": 0.0,
                    "acceleration_max": 0.0,
                }
            return result

        with mock.patch(
                "wam_dataset.build.fit_action", side_effect=broken):
            result = build_dataset(
                self.source, self.output,
                {"phases": [1, 2], "v_cmd_mps": 6.0,
                 "camera_pitch_deg": -15.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertGreater(
            result["rejected"].get("phase2_invalid_fit_errors", 0), 0)

    def test_phase2_rejects_low_fps_or_missing_camera(self):
        make_recording(self.source, with_plan=True, fps=15.0, pitch=None)
        result = build_dataset(
            self.source, self.output,
            {"phases": [1, 2], "v_cmd_mps": 6.0,
             "camera_pitch_deg": -15.0})
        self.assertEqual(result["phase2_samples"], 0)
        self.assertGreater(result["rejected"].get("phase2_low_fps", 0), 0)
        self.assertGreater(
            result["rejected"].get("phase2_camera_missing", 0), 0)

    def test_phase2_requested_but_empty_fails(self):
        make_recording(self.source, with_plan=True)
        proc = self.run_script(self.write_config(
            phases="[1, 2]", v_cmd="null"))
        self.assertEqual(proc.returncode, 20, proc.stderr)
        result = self.parse_result(proc)
        self.assertEqual(result["export_status"], "phase2_unavailable")
        self.assertEqual(result["phase2_samples"], 0)
        manifest = validate_dataset(Path(result["output_dir"]))
        self.assertFalse(manifest["phases"]["2"])

    def test_batch_uses_collection_python(self):
        text = (ROOT / "runtime" / "utils" / "batch.sh").read_text(
            encoding="utf-8")
        self.assertIn('"$COLLECTION_PYTHON_BIN" "$SCHEDULER"', text)

    def test_batch_manifest_reports_export_failure(self):
        import scheduler

        batch_dir = self.root / "batch_manifest"
        state = {
            "scenes": {
                "s": {
                    "status": "complete",
                    "committed_groups": {
                        "1": {
                            "attempt_id": "a",
                            "manifest": "groups/s/1/a.json",
                            "committed_at": "",
                            "wam_export": {"status": "phase2_unavailable"},
                        },
                    },
                    "missing_groups": [],
                },
            },
        }
        plan = {
            "scenes": [
                {"scene_key": "s", "scene_name": "s", "expected_groups": 1},
            ],
            "config": {},
        }
        payload = scheduler.build_batch_manifest(
            batch_dir, "batch", state, plan)
        self.assertFalse(payload["wam_export"]["complete"])
        self.assertEqual(
            payload["wam_export"]["failures"][0]["status"],
            "phase2_unavailable")

    def test_empty_phase1_does_not_publish(self):
        make_recording(self.source, frames=3)
        proc = self.run_script(self.write_config())
        self.assertEqual(proc.returncode, 21, proc.stderr)
        result = self.parse_result(proc)
        self.assertEqual(result["phase1_samples"], 0)
        self.assertFalse(result["published"])

    def test_main_reports_unexpected_error(self):
        with mock.patch(
                "wam_dataset.build.build_dataset",
                side_effect=OSError("disk full")):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                code = build_main([
                    "--source", str(self.source),
                    "--output", str(self.output),
                    "--config-json", "{}",
                ])
        self.assertEqual(code, 21)
        payload = json.loads(out.getvalue().splitlines()[-1])
        self.assertEqual(payload["export_status"], "failed")
        self.assertIn("disk full", payload["error"])

    def test_batch_only_accepted_attempts(self):
        import scheduler

        batch_dir = self.root / "batch"
        artifact = batch_dir / "artifacts" / "scene" / "g" / "attempt"
        artifact.mkdir(parents=True)
        scheduler_instance = scheduler.Scheduler(
            batch_dir, "batch", {
                "wam_export": {
                    "enabled": True,
                    "phases": [1],
                    "v_cmd_mps": None,
                    "output_dir": str(self.output),
                },
            }, runner=None, log=lambda *_: None)
        with mock.patch("wam_dataset.build.build_dataset") as build:
            build.return_value = {
                "published": True,
                "phase2_unavailable": False,
                "phase1_samples": 1,
                "phase2_samples": 0,
                "export_id": "exp",
                "output_dir": str(self.output),
            }
            result = scheduler_instance._export_committed_group(
                {"scene_key": "scene"}, "g", "attempt")
        self.assertEqual(result["status"], "ok")
        build.assert_called_once()
        source = Path(build.call_args[0][0])
        self.assertEqual(source, artifact)
        text = (ROOT / "tools" / "batch_collection" / "scheduler.py").read_text(
            encoding="utf-8")
        self.assertIn("_export_committed_group", text)
        self.assertLess(
            text.index("manifest.commit_group"),
            text.index("_export_committed_group(scene"))


if __name__ == "__main__":
    unittest.main()
