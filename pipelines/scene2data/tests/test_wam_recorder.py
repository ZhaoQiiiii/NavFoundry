import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))
sys.path.insert(0, str(ROOT / "runtime" / "utils"))

from wam_recorder import RecordingError, WamRecorder  # noqa: E402
from collection_config import (  # noqa: E402
    ConfigError,
    emit_shell,
    load_collection_config,
)

MINIMAL = """
profile: zero-foundry-collection
container: {name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data-legacy, renderer_image: robokit:latest}
paths: {datasets_dir: /data/ds, data_output_dir: ""}
dataset: {name: InteriorGS, target_scene: "", target_type: point}
preprocess:
  denoise: {max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}
collection: {max_scenes: 10, lidar_render_enabled: true}
task: {groups: 10, targets: 5}
"""


class RecorderTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "sample"
        self.metadata = {
            "scene": "0001_839920",
            "group_id": "1",
            "cycle": 1,
            "simulator": "perfect_drone",
        }
        self.rec = WamRecorder(self.dir, self.metadata)

    def tearDown(self):
        try:
            self.rec.close({"state": "test_teardown"})
        except RecordingError:
            pass
        self.tmp.cleanup()

    def make_image(self, relative):
        path = self.dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"image")
        return relative

    def frame_row(self, **overrides):
        rgb = self.make_image("images/front/camera0_00000.jpg")
        depth = self.make_image("depth_images/front/depth_camera0_00000.png")
        row = {
            "frame_id": 0,
            "rgb": rgb,
            "depth": depth,
            "rgb_stamp_ns": 100,
            "depth_stamp_ns": 101,
            "state_stamp_ns": 102,
            "render_pose_stamp_ns": 103,
            "render_pose_id": "bridge-1",
            "state_source": "odom",
            "render_state_source": "render_pose",
            "position": [1.0, 2.0, 3.0],
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "orientation_order": "xyzw",
            "velocity": [0.1, 0.2, 0.3],
            "acceleration": None,
            "jerk": None,
            "valid": True,
            "sync_error_ns": 1,
        }
        row.update(overrides)
        return row

    def read_frames(self):
        path = self.dir / "frames.jsonl"
        return [json.loads(line) for line in path.read_text(
            encoding="utf-8").splitlines() if line]

    def read_events(self):
        path = self.dir / "events.jsonl"
        return [json.loads(line) for line in path.read_text(
            encoding="utf-8").splitlines() if line]

    def read_manifest(self):
        return json.loads(
            (self.dir / "recording.json").read_text(encoding="utf-8"))


class WamRecorderTests(RecorderTestBase):
    def test_preserve_nanosecond_times(self):
        stamps = {
            "rgb_stamp_ns": 1_765_000_000_123_456_789,
            "depth_stamp_ns": 1_765_000_000_123_456_790,
            "state_stamp_ns": 1_765_000_000_123_456_791,
            "render_pose_stamp_ns": 1_765_000_000_123_456_792,
        }
        self.rec.write_frame(self.frame_row(**stamps))
        self.rec.write_event({
            "event": "marker",
            "stamp_ns": 1_765_000_000_123_456_793,
            "details": {},
        })
        self.rec.close({"state": "ok"})

        frame = self.read_frames()[0]
        for key, value in stamps.items():
            self.assertEqual(frame[key], value)
        self.assertEqual(
            self.read_events()[0]["stamp_ns"], 1_765_000_000_123_456_793)

    def test_record_reference_and_render_state(self):
        self.rec.write_frame(self.frame_row(
            reference_position=[1.1, 2.1, 3.1],
            reference_orientation=[0.0, 0.0, 0.0, 1.0],
            render_pose_position=[1.2, 2.2, 3.2],
            render_pose_orientation=[0.0, 0.0, 0.0, 1.0],
            render_pose_id="bridge-42",
        ))
        self.rec.close({"state": "ok"})
        frame = self.read_frames()[0]
        self.assertEqual(frame["state_source"], "odom")
        self.assertEqual(frame["render_state_source"], "render_pose")
        self.assertEqual(frame["reference_position"], [1.1, 2.1, 3.1])
        self.assertEqual(frame["render_pose_position"], [1.2, 2.2, 3.2])
        self.assertEqual(frame["render_pose_id"], "bridge-42")
        self.assertEqual(frame["orientation_order"], "xyzw")
        self.assertEqual(frame["orientation_wxyz"], [1.0, 0.0, 0.0, 0.0])

    def test_failed_image_has_no_success_frame(self):
        ok = self.rec.write_frame(self.frame_row(
            rgb="images/front/does_not_exist.jpg"))
        self.assertFalse(ok)
        self.rec.close({"state": "ok"})
        self.assertEqual(self.read_frames(), [])
        events = self.read_events()
        dropped = [event for event in events if event["event"] == "frame_dropped"]
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["details"]["frame_id"], 0)

    def test_goal_adjustment_timeline(self):
        self.rec.write_event({
            "event": "goal",
            "stamp_ns": 100,
            "details": {
                "goal_id": "g0",
                "source": "raw",
                "position": [1.0, 2.0, 3.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "orientation_order": "xyzw",
            },
        })
        self.rec.write_event({
            "event": "goal",
            "stamp_ns": 200,
            "details": {
                "goal_id": "g1",
                "source": "adjusted",
                "adjusts_goal_id": "g0",
                "position": [1.5, 2.0, 3.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "orientation_order": "xyzw",
            },
        })
        self.rec.close({"state": "ok"})

        events = self.read_events()
        self.assertEqual([e["event"] for e in events], ["goal", "goal"])
        self.assertEqual(events[0]["details"]["goal_id"], "g0")
        self.assertEqual(events[1]["details"]["adjusts_goal_id"], "g0")
        timeline = self.read_manifest()["goal_timeline"]
        self.assertEqual(timeline["raw_goal_ids"], ["g0"])
        self.assertEqual(timeline["adjusted_goal_ids"], ["g1"])
        self.assertEqual(timeline["effective_goal_id"], "g1")

    def test_heartbeat_not_new_plan(self):
        plan = {
            "plan_id": "p1",
            "trajectory_id": 1,
            "start_WT_pos": {"sec": 10, "nsec": 0},
            "coef_pos_x": [1.0, 2.0, 3.0],
            "coef_pos_y": [4.0, 5.0, 6.0],
            "coef_pos_z": [7.0, 8.0, 9.0],
            "time_pos": [0.0, 1.6],
        }
        self.rec.write_event({
            "event": "plan", "stamp_ns": 100, "details": dict(plan)})
        self.rec.write_event({
            "event": "plan",
            "stamp_ns": 200,
            "details": {"plan_id": "p1", "trajectory_id": 1,
                        "heartbeat": True},
        })
        self.rec.write_event({
            "event": "plan",
            "stamp_ns": 300,
            "details": dict(plan, plan_id="p2", trajectory_id=2),
        })
        self.rec.close({"state": "ok"})

        events = self.read_events()
        self.assertEqual(
            [e["event"] for e in events],
            ["plan", "plan_heartbeat", "plan"])
        manifest = self.read_manifest()
        self.assertEqual(manifest["plans"], ["p1", "p2"])
        self.assertEqual(manifest["plan_count"], 2)
        self.assertEqual(manifest["heartbeat_count"], 1)

    def test_recording_ids_differ_on_retry(self):
        retry_dir = Path(self.tmp.name) / "sample_retry"
        retry = WamRecorder(retry_dir, dict(self.metadata))
        try:
            self.assertNotEqual(self.rec.recording_id, retry.recording_id)
        finally:
            retry.close({"state": "ok"})
        self.assertEqual(
            self.read_manifest()["recording_id"], self.rec.recording_id)
        self.assertEqual(
            json.loads((retry_dir / "recording.json").read_text(
                encoding="utf-8"))["recording_id"],
            retry.recording_id)


class WamConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, text=MINIMAL):
        path = self.root / "base.yaml"
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return load_collection_config(path)[0]

    def test_v_cmd_null_is_recorded_as_empty(self):
        config = self.load(MINIMAL + """
wam_export:
  enabled: true
  phases: [1, 2]
  v_cmd_mps: null
  output_dir: ""
""")
        text = "\n".join(emit_shell(config))
        self.assertIn("export WAM_EXPORT_ENABLED=True", text)
        self.assertIn("export WAM_EXPORT_PHASES=1,2", text)
        self.assertIn("export WAM_V_CMD_MPS=''", text)

    def test_positive_v_cmd_is_explicit(self):
        config = self.load(MINIMAL + """
wam_export:
  enabled: true
  phases: [2]
  v_cmd_mps: 6.5
  output_dir: /data/wam
""")
        text = "\n".join(emit_shell(config))
        self.assertIn("export WAM_V_CMD_MPS=6.5", text)
        self.assertIn("export WAM_EXPORT_PHASES=2", text)
        self.assertIn("export WAM_EXPORT_OUTPUT_DIR=/data/wam", text)

    def test_wam_export_defaults(self):
        config = self.load()
        self.assertEqual(config["wam_export"]["enabled"], True)
        self.assertEqual(config["wam_export"]["phases"], [1, 2])
        self.assertIsNone(config["wam_export"]["v_cmd_mps"])

    def test_unknown_wam_export_field_rejected(self):
        with self.assertRaisesRegex(
                ConfigError, "collection_config_unknown_key: wam_export.typo"):
            self.load(MINIMAL + """
wam_export:
  typo: 1
""")

    def test_illegal_v_cmd_rejected(self):
        for value in ("0", "-1", "fast"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ConfigError, "wam_export.v_cmd_mps"):
                    self.load(MINIMAL + """
wam_export:
  v_cmd_mps: %s
""" % value)


class WamCollectionIntegrationTests(unittest.TestCase):
    def test_data_saver_creates_recorder(self):
        text = (ROOT / "tools" / "data_collection" / "data_saver.py").read_text(
            encoding="utf-8")
        self.assertIn("WamRecorder", text)
        self.assertIn("ZW_WAM_RECORD_METADATA", text)

    def test_data_saver_does_not_shadow_pathlib_path(self):
        text = (ROOT / "tools" / "data_collection" / "data_saver.py").read_text(
            encoding="utf-8")
        self.assertIn("from nav_msgs.msg import Odometry, Path as RosPath", text)
        self.assertIn('rospy.Subscriber("/goals_list", RosPath', text)
        self.assertIn("WamRecorder(Path(self.output_dir), self.wam_metadata)",
                      text)

    def test_data_saver_uses_in_memory_sample_without_video(self):
        text = (ROOT / "tools" / "data_collection" / "data_saver.py").read_text(
            encoding="utf-8")
        self.assertIn("SampleBuffer", text)
        self.assertNotIn("np.savez_compressed", text)
        self.assertNotIn("ffmpeg", text)
        self.assertNotIn("video_procs", text)
        self.assertIn("ZW_RECORD_COLOR", text)
        self.assertIn("ZW_RECORD_DEPTH", text)

    def test_run_data_saver_checks_closed_recording(self):
        text = (ROOT / "runtime" / "utils" / "run_data_saver.sh").read_text(
            encoding="utf-8")
        self.assertIn("recording.json", text)
        self.assertIn("wam_recording_closed", text)
        self.assertIn("ZW_WAM_RECORD", text)

    def test_run_data_saver_exposes_super_message_path(self):
        text = (ROOT / "runtime" / "utils" / "run_data_saver.sh").read_text(
            encoding="utf-8")
        self.assertIn(
            "vendor/SUPER/devel/lib/python3/dist-packages", text)
        self.assertIn("PYTHONPATH", text)

    def test_run_data_saver_uses_sample_summary(self):
        text = (ROOT / "runtime" / "utils" / "run_data_saver.sh").read_text(
            encoding="utf-8")
        self.assertIn("sample_summary.py", text)
        self.assertIn("FRAMES", text)
        self.assertIn("RGB_FRAMES", text)
        self.assertIn("DEPTH_FRAMES", text)
        self.assertNotIn("TARGETS", text)
        self.assertNotIn("DATA_ROWS", text)
        self.assertNotIn("IMAGE_DIR/front", text)

    def test_collect_group_propagates_wam_environment(self):
        text = (ROOT / "runtime" / "collect_group.sh").read_text(
            encoding="utf-8")
        for key in ("ZW_WAM_RECORD", "ZW_WAM_RECORD_METADATA",
                    "ZW_WAM_GROUP_ID", "ZW_WAM_CYCLE", "ZW_WAM_SCENE_NAME"):
            self.assertIn(key, text)

    def test_goal_sender_multi_waits_for_data_saver(self):
        text = (ROOT / "runtime" / "utils" / "run_goal_sender.sh").read_text(
            encoding="utf-8")
        self.assertNotIn('touch "$DATA_SAVER_READY_FILE"', text)
        self.assertIn('while [ ! -f "$DATA_SAVER_READY_FILE" ]', text)

    def test_bridge_copies_pose_seq_to_header(self):
        bridge = (ROOT / "vendor" / "RoboKit" / "tools" / "GsplatRender"
                  / "runtime" / "gsplat_ros_bridge.py").read_text(
                      encoding="utf-8")
        self.assertIn('pose_seq = int(header["pose_seq"])', bridge)
        self.assertIn("rgb_raw.header.seq = pose_seq", bridge)
        protocol = (ROOT / "runtime" / "renderer_service"
                    / "protocol.py").read_text(encoding="utf-8")
        self.assertIn("/opt/gsplat-render/runtime", protocol)
        data_saver = (ROOT / "tools" / "data_collection"
                      / "data_saver.py").read_text(encoding="utf-8")
        self.assertIn("render_pose_verified", data_saver)
        self.assertIn("pose_seq", data_saver)
        self.assertIn("image_stamp_ns == state_stamp_ns", data_saver)
        self.assertIn('frame_meta["render_pose_position"]', data_saver)
        self.assertIn("CameraInfo", data_saver)


FAKE_PYTHON = r"""#!/bin/bash
set -u
if [ "${1:-}" = "-" ]; then exec "$REAL_PYTHON" "$@"; fi
case "${1:-}" in
  *data_saver.py)
    out=""
    for arg in "$@"; do out="$arg"; done
    mkdir -p "$out"
    if [ "${FAKE_ARRAYS:-1}" = "1" ]; then
      "$REAL_PYTHON" - "$out" "$FAKE_FRAMES" <<'PY'
import pathlib
import sys
import numpy as np

root = pathlib.Path(sys.argv[1])
frames = int(sys.argv[2])
np.save(root / "state.npy", np.zeros((frames, 12), dtype=np.float32))
np.save(root / "quat.npy",
        np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (frames, 1)))
np.save(root / "timestamps.npy",
        np.arange(frames, dtype=np.float64) / 30.0)
np.save(root / "depth.npy",
        np.full((frames, 4, 5), 5000, dtype=np.uint16))
PY
    fi
    if [ "${FAKE_WAM:-0}" = "1" ]; then
      printf '{"closed": %s}\n' "${FAKE_WAM_CLOSED:-true}" \
        > "$out/recording.json"
    fi
    exit "${FAKE_SAVER_RC:-0}"
    ;;
  *sample_summary.py)
    printf 'FRAMES=%s\nRGB_FRAMES=%s\nDEPTH_FRAMES=%s\nHEIGHT=4\nWIDTH=5\nSAMPLE_VALID=%s\n' \
      "${FAKE_FRAMES:-2}" "${FAKE_RGB_FRAMES:-2}" \
      "${FAKE_DEPTH_FRAMES:-2}" "${FAKE_VALID:-1}"
    exit "${FAKE_SUMMARY_RC:-0}"
    ;;
esac
exit 0
"""


class RunDataSaverWrapperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        fake = self.bin / "python3"
        fake.write_text(FAKE_PYTHON, encoding="utf-8")
        fake.chmod(0o755)
        self.save_dir = self.root / "collect_data"
        self.output_dir = self.save_dir / "1"

    def tearDown(self):
        self.tmp.cleanup()

    def run_wrapper(self, **overrides):
        env = os.environ.copy()
        env.update({
            "PATH": "%s:%s" % (self.bin, env.get("PATH", "")),
            "REAL_PYTHON": sys.executable,
            "COLLECTION_CONFIG": str(ROOT / "configs" / "base.yaml"),
            "ZW_RECORD_COLOR": "0",
            "ZW_RECORD_DEPTH": "1",
            "ZW_WAM_RECORD": "0",
            "FAKE_FRAMES": "2",
            "FAKE_RGB_FRAMES": "2",
            "FAKE_DEPTH_FRAMES": "2",
            "FAKE_VALID": "1",
            "FAKE_ARRAYS": "1",
            "FAKE_SAVER_RC": "0",
            "FAKE_WAM": "0",
            "FAKE_WAM_CLOSED": "true",
        })
        env.update({key: str(value) for key, value in overrides.items()})
        return subprocess.run(
            ["bash", str(ROOT / "runtime/utils/run_data_saver.sh"),
             str(self.save_dir)],
            env=env, capture_output=True, text=True,
        )

    def result(self):
        return json.loads(
            (self.output_dir / "saver_result.json").read_text(
                encoding="utf-8"))

    def test_success_writes_ok_last(self):
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = self.result()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["frames"], 2)
        self.assertEqual(payload["depth_frames"], 2)
        self.assertEqual(payload["exit_code"], 0)
        self.assertTrue((self.output_dir / "README.txt").is_file())

    def test_nonzero_exit_with_complete_arrays_is_failed(self):
        result = self.run_wrapper(FAKE_SAVER_RC="3")
        self.assertEqual(result.returncode, 3, result.stderr)
        payload = self.result()
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(payload["exit_code"], 3)

    def test_unclosed_wam_recording_is_failed(self):
        result = self.run_wrapper(
            ZW_WAM_RECORD="1", FAKE_WAM="1", FAKE_WAM_CLOSED="false")
        self.assertNotEqual(result.returncode, 0)
        payload = self.result()
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(payload["wam_recording"], 1)
        self.assertEqual(payload["wam_recording_closed"], 0)

    def test_invalid_sample_summary_is_failed(self):
        result = self.run_wrapper(FAKE_VALID="0")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.result()["status"], "failed")

    def test_enabled_modality_frame_mismatch_is_failed(self):
        result = self.run_wrapper(FAKE_DEPTH_FRAMES="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.result()["status"], "failed")


if __name__ == "__main__":
    unittest.main()
