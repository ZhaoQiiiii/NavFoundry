import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))
sys.path.insert(0, str(ROOT / "tools" / "batch_collection"))

from wam_dataset.build import build_dataset, main as build_main  # noqa: E402
from wam_dataset.contract import validate_dataset  # noqa: E402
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
  executions: 1
  targets: 3
wam_export:
  enabled: true
  phases: {phases}
  v_cmd_mps: {v_cmd}
  output_dir: ""
"""


def write_depth(path, value=5000):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((H, W), value, dtype=np.uint16)).save(path)


def make_recording(source, name="rec", frames=25, closed=True,
                   render_verified=True, with_plan=False):
    rec_dir = source / name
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
        stamp = index / 15.0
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
            "render_pose_verified": render_verified,
            "position": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "orientation_order": "xyzw",
            "velocity": [0.0, 0.0, 0.0],
            "acceleration": [0.0, 0.0, 0.0],
            "jerk": [0.0, 0.0, 0.0],
            "valid": True,
            "sync_error_ns": 0,
        })
    if with_plan:
        rec.write_event({
            "event": "plan",
            "stamp_ns": 0,
            "details": {
                "plan_id": "p1",
                "trajectory_id": 1,
                "ctrl_world": [
                    [0.0, 0.0, 0.0] for _ in range(8)
                ],
            },
        })
    rec.close({"state": "closed" if closed else "open"})
    if not closed:
        manifest = json.loads((rec_dir / "recording.json").read_text())
        manifest["closed"] = False
        manifest["status"] = {"state": "open"}
        (rec_dir / "recording.json").write_text(json.dumps(manifest))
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
            "bash", str(ROOT / "scripts" / "build_wam_dataset.sh"),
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
        self.assertEqual(
            len(list(export.glob("clips/*/depth.npy"))), 1)
        self.assertLess(
            int(samples["frame_indices"].max()),
            int(np.load(depth_path, mmap_mode="r").shape[0]))
        self.assertTrue(np.all(phase2["sample_indices"] < len(samples["sample_ids"])))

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
        text = (ROOT / "scripts" / "cli" / "batch.sh").read_text(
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
