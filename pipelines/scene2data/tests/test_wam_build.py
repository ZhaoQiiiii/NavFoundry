import json
import sys
import tempfile
import unittest
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from wam_dataset.build import build_dataset  # noqa: E402
from wam_dataset.contract import load_batch, validate_dataset  # noqa: E402
from wam_recorder import WamRecorder  # noqa: E402

H = 96
W = 160
GOAL = [10.0, 0.0, 0.0]


def write_depth(path, value, zero_pixel=False):
    image = np.full((H, W), int(value), dtype=np.uint16)
    if zero_pixel:
        image[0, 0] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


class BuildTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.source = Path(self.tmp.name) / "source"
        self.output = Path(self.tmp.name) / "wam"
        self.source.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def make_recording(self, name, times, *, scene="scene_a",
                       depth_value=5000, zero_pixel_indices=(),
                       positions=None, velocities=None, orientations=None,
                       render_pose_positions=None, extra_events=(),
                       goal=None, sync_error_ns=0, close_status=None):
        rec_dir = self.source / name
        rec = WamRecorder(rec_dir, {
            "record_identity": {
                "dataset": "test",
                "scene": scene,
                "group_id": "1",
                "cycle": 1,
            },
            "camera": {"source": "test"},
            "v_cmd_mps": None,
            "phases": [1],
        })
        goal = GOAL if goal is None else goal
        rec.write_event({
            "event": "goal",
            "stamp_ns": max(0, int(round(times[0] * 1e9)) - 1),
            "details": {
                "goal_id": "g0",
                "source": "raw",
                "position": list(goal),
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "orientation_order": "xyzw",
            },
        })

        for index, stamp in enumerate(times):
            rgb_rel = "images/front/camera0_%05d.jpg" % index
            depth_rel = "depth_images/front/depth_camera0_%05d.png" % index
            (rec_dir / rgb_rel).parent.mkdir(parents=True, exist_ok=True)
            (rec_dir / rgb_rel).write_bytes(b"rgb")
            write_depth(
                rec_dir / depth_rel, depth_value,
                zero_pixel=index in zero_pixel_indices)
            position = (
                positions[index] if positions is not None else [0.0, 0.0, 0.0])
            velocity = (
                velocities[index] if velocities is not None else [0.0, 0.0, 0.0])
            orientation = (
                orientations[index] if orientations is not None
                else [0.0, 0.0, 0.0, 1.0])
            row = {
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
                "position": list(position),
                "orientation": list(orientation),
                "orientation_order": "xyzw",
                "velocity": list(velocity),
                "acceleration": [0.0, 0.0, 0.0],
                "jerk": [0.0, 0.0, 0.0],
                "valid": True,
                "sync_error_ns": sync_error_ns,
            }
            if render_pose_positions is not None:
                row["render_pose_position"] = list(
                    render_pose_positions[index])
                row["render_pose_orientation"] = list(orientation)
                row["render_pose_orientation_order"] = "xyzw"
            rec.write_frame(row)

        for event in extra_events:
            rec.write_event(event)
        rec.close(close_status or {"state": "closed"})
        return rec_dir

    def make_legacy(self, relative, goals, frames=25):
        directory = self.source / relative
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "images" / "front").mkdir(parents=True, exist_ok=True)
        (directory / "depth_images" / "front").mkdir(
            parents=True, exist_ok=True)
        rows = []
        for index in range(frames):
            stamp = index / 15.0
            rgb_name = "camera0_%05d.jpg" % index
            depth_name = "depth_camera0_%05d.png" % index
            (directory / "images" / "front" / rgb_name).write_bytes(b"rgb")
            write_depth(directory / "depth_images" / "front" / depth_name,
                        5000)
            rows.append(
                "%.6f,0,0,0,0,0,0,1,%s,%s" % (
                    stamp, rgb_name, depth_name))
        (directory / "data.csv").write_text(
            "header\n" + "\n".join(rows) + "\n", encoding="utf-8")
        target_rows = [
            "目标点ID,时间戳(秒),位置X,位置Y,位置Z,"
            "姿态X,姿态Y,姿态Z,姿态W"
        ]
        for index, (stamp, position) in enumerate(goals):
            target_rows.append("%d,%s,%s,%s,%s,0,0,0,1" % (
                index + 1, stamp, position[0], position[1], position[2]))
        (directory / "target_points.csv").write_text(
            "\n".join(target_rows) + "\n", encoding="utf-8")
        return directory

    def build(self, config=None):
        merged = {"phases": [1], "v_cmd_mps": None}
        if config:
            merged.update(config)
        return build_dataset(self.source, self.output, merged)


class Phase1BuildTests(BuildTestBase):
    def test_15hz_time_windows(self):
        self.make_recording(
            "rec15", [index / 15.0 for index in range(61)])
        result = self.build()
        self.assertGreater(result["phase1_samples"], 0)
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        self.assertFalse(manifest["phases"]["2"])
        samples = np.load(export / manifest["clips"][0]["samples"])

        starts = np.where(np.isclose(samples["timestamps"][:, 0], 0.0))[0]
        self.assertEqual(len(starts), 1)
        row = starts[0]
        np.testing.assert_array_equal(
            samples["frame_indices"][row], np.arange(9) * 3)
        np.testing.assert_allclose(
            samples["timestamps"][row], np.arange(9) * 0.2, atol=1e-6)
        state_goal = samples["state_goal"][row]
        np.testing.assert_allclose(state_goal[0:3], 0.0)
        np.testing.assert_allclose(state_goal[3:12], 0.0)
        np.testing.assert_allclose(state_goal[12:16], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(state_goal[16:19], [10.0, 0.0, 0.0])
        np.testing.assert_allclose(state_goal[19:25], 0.0)

        batch = load_batch(export, manifest["clips"][0]["clip_id"], [0], phase=1)
        self.assertEqual(batch["depth"].shape, (1, 9, 1, 96, 160))

    def test_earlier_frame_wins_tie(self):
        times = [0.0, 0.18, 0.22, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
        self.make_recording("rec_tie", times)
        result = self.build()
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        samples = np.load(export / manifest["clips"][0]["samples"])
        row = np.where(np.isclose(samples["timestamps"][:, 0], 0.0))[0][0]
        self.assertAlmostEqual(samples["timestamps"][row, 1], 0.18, places=6)

    def test_cut_on_goal_gap_and_failure(self):
        first = [index / 15.0 for index in range(16)]       # 0..1.0
        second = [3.0 + index / 15.0 for index in range(16)]  # 3.0..4.0
        events = [
            {
                "event": "goal",
                "stamp_ns": int(round(1.0 * 1e9)),
                "details": {
                    "goal_id": "g1",
                    "source": "adjusted",
                    "adjusts_goal_id": "g0",
                    "position": [20.0, 0.0, 0.0],
                    "orientation": [0.0, 0.0, 0.0, 1.0],
                    "orientation_order": "xyzw",
                },
            },
            {
                "event": "frame_dropped",
                "stamp_ns": int(round(3.0 * 1e9)),
                "details": {"frame_id": 16, "reason": "failed"},
            },
        ]
        self.make_recording(
            "rec_cut", first + second, extra_events=events)
        result = self.build()
        if not result["published"]:
            self.assertEqual(result["phase1_samples"], 0)
            return
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        samples = np.load(export / manifest["clips"][0]["samples"])
        for times in samples["timestamps"]:
            self.assertFalse(times[0] < 1.0 < times[-1])
            self.assertFalse(times[0] < 3.0 < times[-1])

    def test_no_future_padding(self):
        self.make_recording(
            "rec_short", [index / 15.0 for index in range(16)])
        result = self.build()
        self.assertEqual(result["phase1_samples"], 0)
        self.assertGreater(result["rejected"].get("missing_future", 0), 0)

    def test_body_state_matches_render_pose(self):
        times = [index / 15.0 for index in range(25)]
        yaw = np.pi / 2.0
        orientation = [0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)]
        self.make_recording(
            "rec_pose", times,
            positions=[[1.0, 0.0, 0.0] for _ in times],
            velocities=[[1.0, 0.0, 0.0] for _ in times],
            orientations=[orientation for _ in times],
            render_pose_positions=[[2.0, 0.0, 0.0] for _ in times],
        )
        result = self.build()
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        samples = np.load(export / manifest["clips"][0]["samples"])
        row = np.where(np.isclose(samples["timestamps"][:, 0], 0.0))[0][0]
        state_goal = samples["state_goal"][row]
        np.testing.assert_allclose(
            state_goal[3:6], [0.0, -1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(
            state_goal[16:19], [0.0, -8.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(
            state_goal[12:16],
            [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], atol=1e-6)

    def test_zero_depth_rejected(self):
        self.make_recording(
            "rec_zero", [index / 15.0 for index in range(35)],
            zero_pixel_indices={0})
        result = self.build()
        self.assertGreater(result["rejected"].get("zero_depth", 0), 0)
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        samples = np.load(export / manifest["clips"][0]["samples"])
        self.assertGreater(len(samples["sample_ids"]), 0)
        self.assertTrue(np.all(samples["frame_indices"] > 0))

    def test_missing_action_keeps_phase1(self):
        self.make_recording(
            "rec_no_action", [index / 15.0 for index in range(25)])
        result = self.build()
        self.assertGreater(result["phase1_samples"], 0)
        self.assertEqual(result["phase2_samples"], 0)
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        self.assertFalse(manifest["phases"]["2"])
        for clip in manifest["clips"]:
            self.assertEqual(clip["K"], 0)
            self.assertNotIn("phase2_samples", clip)

    def test_frozen_scene_split(self):
        self.make_recording(
            "rec_scene_a", [index / 15.0 for index in range(25)],
            scene="scene_a")
        self.make_recording(
            "rec_scene_b", [index / 15.0 for index in range(25)],
            scene="scene_b")
        first = self.build()
        first_manifest = validate_dataset(Path(first["output_dir"]))
        first_splits = {
            clip["scene_id"]: clip["split"]
            for clip in first_manifest["clips"]
        }
        second = self.build()
        second_manifest = validate_dataset(Path(second["output_dir"]))
        second_splits = {
            clip["scene_id"]: clip["split"]
            for clip in second_manifest["clips"]
        }
        self.assertEqual(first_splits, second_splits)

        override = self.build({"splits": {"scene_a": "test"}})
        override_manifest = validate_dataset(Path(override["output_dir"]))
        override_splits = {
            clip["scene_id"]: clip["split"]
            for clip in override_manifest["clips"]
        }
        self.assertEqual(override_splits["scene_a"], "test")

    def test_changed_input_gets_new_export_id(self):
        rec_dir = self.make_recording(
            "rec_change", [index / 15.0 for index in range(25)])
        first = self.build()
        frames_path = rec_dir / "frames.jsonl"
        with frames_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "frame_id": 25,
                "rgb": "images/front/camera0_00025.jpg",
                "depth": "depth_images/front/depth_camera0_00025.png",
                "rgb_stamp_ns": 2000000000,
                "depth_stamp_ns": 2000000000,
                "state_stamp_ns": 2000000000,
                "render_pose_stamp_ns": 2000000000,
                "position": [0.0, 0.0, 0.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "orientation_order": "xyzw",
                "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                "valid": True,
                "sync_error_ns": 0,
            }) + "\n")
        second = self.build()
        self.assertNotEqual(first["export_id"], second["export_id"])
        self.assertNotEqual(first["output_dir"], second["output_dir"])

    def test_legacy_scene_ids_use_scene_directory(self):
        self.make_legacy(
            "InteriorGS/scene_a/point/1/1/1", [(0, [5.0, 0.0, 0.0])],
            frames=35)
        self.make_legacy(
            "InteriorGS/scene_b/point/1/1/1", [(0, [5.0, 0.0, 0.0])],
            frames=35)
        result = self.build()
        manifest = validate_dataset(Path(result["output_dir"]))
        self.assertEqual(
            {clip["scene_id"] for clip in manifest["clips"]},
            {"scene_a", "scene_b"})

    def test_legacy_goal_timeline_is_per_target(self):
        self.make_legacy(
            "InteriorGS/scene_c/point/1/1/1",
            [(0, [5.0, 0.0, 0.0]), (10, [50.0, 0.0, 0.0])],
            frames=35)
        result = self.build()
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        samples = np.load(export / manifest["clips"][0]["samples"])
        self.assertGreater(len(samples["sample_ids"]), 0)
        for row in range(len(samples["sample_ids"])):
            if samples["timestamps"][row, 0] < 10.0:
                self.assertAlmostEqual(
                    float(samples["state_goal"][row, 16]), 5.0, places=4)

    def test_camera_metadata_copied_to_manifest(self):
        camera = {
            "source": "camera_info",
            "color": {"K": [100.0, 0.0, 80.0, 0.0, 100.0, 48.0, 0.0, 0.0, 1.0],
                      "width": 160, "height": 96},
        }
        self.make_recording(
            "rec_camera", [index / 15.0 for index in range(25)],
            close_status={"state": "closed", "camera": camera})
        result = self.build()
        manifest = validate_dataset(Path(result["output_dir"]))
        camera_entry = manifest["clips"][0]["camera"]
        self.assertEqual(camera_entry["source"], "camera_info")
        self.assertIn("output_K", camera_entry)
        self.assertEqual(camera_entry["resize"]["output_width"], 160)
        self.assertEqual(camera_entry["resize"]["output_height"], 96)

    def test_interrupted_recording_is_rejected(self):
        self.make_recording(
            "rec_interrupted", [index / 15.0 for index in range(25)],
            close_status={"state": "closed", "interrupted": True})
        result = self.build()
        self.assertFalse(result["published"])
        self.assertEqual(result["rejected"].get("interrupted_recording"), 1)


if __name__ == "__main__":
    unittest.main()
