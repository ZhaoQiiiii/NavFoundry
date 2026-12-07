import json
import shutil
import sys
import tempfile
import unittest
import hashlib
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from wam_dataset.build import (  # noqa: E402
    BuildError,
    PREPROCESSING_REVISION,
    build_dataset,
)
from wam_dataset.contract import (  # noqa: E402
    SCHEMA_VERSION,
    load_batch,
    validate_dataset,
)
from wam_recorder import WamRecorder  # noqa: E402

H = 96
W = 160
GOAL = [10.0, 0.0, 0.0]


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
                       depth_zero_fraction=0.0, unverified_indices=(),
                       positions=None, velocities=None, orientations=None,
                       render_pose_positions=None, extra_events=(),
                       goal=None, sync_error_ns=0, close_status=None):
        rec_dir = self.source / name
        rec_dir.mkdir(parents=True, exist_ok=True)
        frames = len(times)
        stamps = np.asarray(times, dtype=np.float64)
        depth = np.full((frames, H, W), depth_value, dtype=np.uint16)
        for index in zero_pixel_indices:
            depth[index, 0, 0] = 0
        if depth_zero_fraction > 0.0:
            count = int(round(depth[0].size * depth_zero_fraction))
            for frame in depth:
                frame.ravel()[:count] = 0
        np.save(rec_dir / "depth.npy", depth)

        positions = (positions if positions is not None
                     else [[0.0, 0.0, 0.0] for _ in range(frames)])
        velocities = (velocities if velocities is not None
                      else [[0.0, 0.0, 0.0] for _ in range(frames)])
        quats = []
        for index in range(frames):
            if orientations is not None:
                x, y, z, w = orientations[index]
                quats.append([w, x, y, z])
            else:
                quats.append([1.0, 0.0, 0.0, 0.0])
        state = np.zeros((frames, 12), dtype=np.float32)
        state[:, 0:3] = np.asarray(positions, dtype=np.float32)
        state[:, 3:6] = np.asarray(velocities, dtype=np.float32)
        np.save(rec_dir / "state.npy", state)
        np.save(rec_dir / "quat.npy",
                np.asarray(quats, dtype=np.float32))
        np.save(rec_dir / "timestamps.npy", stamps)
        intervals = np.diff(stamps)
        measured_fps = (
            float(1.0 / np.median(intervals)) if intervals.size else 30.0)
        (rec_dir / "meta.json").write_text(json.dumps({
            "schema": "zero-foundry/sample-v1",
            "scene_id": scene,
            "group_id": "1",
            "target_index": 1,
            "v_cmd_mps": None,
            "fps": measured_fps,
            "state_frame": "world",
            "quat_order": "wxyz",
            "camera": {"source": "meta", "pitch_deg": 0.0},
        }), encoding="utf-8")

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
            position = positions[index]
            velocity = velocities[index]
            orientation = (
                orientations[index] if orientations is not None
                else [0.0, 0.0, 0.0, 1.0])
            row = {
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
                "render_pose_verified": index not in unverified_indices,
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
        (rec_dir / "saver_result.json").write_text(json.dumps({
            "status": "ok",
            "frames": frames,
            "rgb_frames": 0,
            "depth_frames": frames,
            "record_color": 0,
            "record_depth": 1,
        }), encoding="utf-8")
        return rec_dir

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
            state_goal[16:19], [0.0, -9.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(
            state_goal[12:16],
            [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], atol=1e-6)

    def test_crop_box_landscape_and_wide(self):
        from wam_dataset.build import crop_box
        self.assertEqual(crop_box(640, 480), (0, 48, 640, 384))
        self.assertEqual(crop_box(1280, 720), (40, 0, 1200, 720))

    def test_resize_to_net_center_crops_then_area_averages(self):
        from wam_dataset.build import resize_to_net
        image = np.full((480, 640), 5000.0, dtype=np.float32)
        image[:48, :] = 1000.0
        image[48:52, 0:4] = np.arange(16).reshape(4, 4) * 100.0 + 2000.0
        out = resize_to_net(image)
        self.assertEqual(out.shape, (96, 160))
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[0, 0]), 2750.0, places=3)
        self.assertAlmostEqual(float(out.min()), 2750.0, places=3)

    def test_resize_to_net_non_integer_scale(self):
        from wam_dataset.build import resize_to_net
        image = np.full((720, 1280), 5000.0, dtype=np.float32)
        image[:, :40] = 1000.0
        out = resize_to_net(image)
        self.assertEqual(out.shape, (96, 160))
        self.assertAlmostEqual(float(out.min()), 5000.0, places=3)

    def test_resize_to_net_fractional_pixel_area_weights(self):
        from wam_dataset.build import resize_to_net
        columns = (np.arange(1200) % 2).astype(np.float32)
        out = resize_to_net(np.tile(columns, (720, 1)))
        expected = np.tile(
            [7.0 / 15.0, 7.0 / 15.0, 8.0 / 15.0, 8.0 / 15.0], 40)
        np.testing.assert_allclose(
            out, np.tile(expected, (96, 1)), atol=1e-6)

    def test_output_intrinsics_after_center_crop(self):
        from wam_dataset.build import _with_output_intrinsics
        camera = {"source": "test", "color": {
            "K": [618.6, 0.0, 320.0, 0.0, 618.6, 240.0, 0.0, 0.0, 1.0],
            "width": 640, "height": 480,
        }}
        result = _with_output_intrinsics(camera)
        np.testing.assert_allclose(
            result["output_K"],
            [154.65, 0.0, 80.0, 0.0, 154.65, 48.0, 0.0, 0.0, 1.0],
            atol=1e-6)
        self.assertEqual(
            result["crop"], {"x": 0, "y": 48, "width": 640, "height": 384})

    def test_output_intrinsics_passthrough_without_valid_k(self):
        from wam_dataset.build import _with_output_intrinsics
        camera = {"source": "test"}
        self.assertIs(_with_output_intrinsics(camera), camera)
        malformed = {"source": "test", "color": {
            "K": [1.0, 0.0, 1.0], "width": 640, "height": 480}}
        self.assertIs(_with_output_intrinsics(malformed), malformed)

    def test_output_intrinsics_rejects_bad_values_without_raising(self):
        from wam_dataset.build import _with_output_intrinsics
        valid_k = [618.6, 0.0, 320.0, 0.0, 618.6, 240.0, 0.0, 0.0, 1.0]
        for invalid_fx in ("bad", None, float("nan"), float("inf"), 0.0, -1.0):
            intrinsics = list(valid_k)
            intrinsics[0] = invalid_fx
            camera = {"color": {"K": intrinsics, "width": 640, "height": 480}}
            with self.subTest(invalid_fx=invalid_fx):
                self.assertIs(_with_output_intrinsics(camera), camera)
        for index, label in ((4, "fy"), (2, "cx"), (5, "cy")):
            for value in ("bad", None, float("nan"), float("inf")):
                intrinsics = list(valid_k)
                intrinsics[index] = value
                camera = {"color": {
                    "K": intrinsics, "width": 640, "height": 480}}
                with self.subTest(field=label, value=value):
                    self.assertIs(_with_output_intrinsics(camera), camera)
        for width in (0, -1, "640", 640.5, True, float("nan")):
            camera = {"color": {"K": valid_k, "width": width, "height": 480}}
            with self.subTest(width=width):
                self.assertIs(_with_output_intrinsics(camera), camera)
        for height in (0, -1, "96", 96.5, True, float("nan")):
            camera = {"color": {"K": valid_k, "width": 640, "height": height}}
            with self.subTest(height=height):
                self.assertIs(_with_output_intrinsics(camera), camera)
        bad_last_row = list(valid_k)
        bad_last_row[-1] = 0.0
        camera = {"color": {"K": bad_last_row, "width": 640, "height": 480}}
        self.assertIs(_with_output_intrinsics(camera), camera)
        for index in (1, 3, 6, 7):
            intrinsics = list(valid_k)
            intrinsics[index] = 1.0
            camera = {"color": {
                "K": intrinsics, "width": 640, "height": 480}}
            with self.subTest(nonstandard=index):
                self.assertIs(_with_output_intrinsics(camera), camera)

    def test_bad_camera_metadata_does_not_fail_build(self):
        bad_camera = {
            "source": "test",
            "color": {
                "K": [1.0, 0.0, 1.0],
                "width": 640,
                "height": 480,
            },
        }
        self.make_recording(
            "rec_bad_camera", [index / 15.0 for index in range(25)],
            close_status={"state": "closed", "camera": bad_camera})
        result = self.build()
        self.assertGreater(result["phase1_samples"], 0)
        manifest = validate_dataset(Path(result["output_dir"]))
        self.assertEqual(manifest["clips"][0]["camera"], bad_camera)
        self.assertNotIn("output_K", manifest["clips"][0]["camera"])

    def _write_native_depth(self, path, image):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(image, dtype=np.uint16)).save(path)

    def test_single_invalid_pixel_no_longer_drops_window(self):
        self.make_recording(
            "rec_invalid", [index / 15.0 for index in range(35)],
            zero_pixel_indices={0})
        result = self.build()
        self.assertGreater(result["phase1_samples"], 0)
        self.assertEqual(result["rejected"].get("invalid_depth", 0), 0)
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        samples = np.load(export / manifest["clips"][0]["samples"])
        self.assertTrue(np.any(np.isclose(samples["timestamps"][:, 0], 0.0)))
        depth = np.load(export / manifest["clips"][0]["depth"], mmap_mode="r")
        self.assertTrue(np.all(np.isfinite(depth)))
        self.assertAlmostEqual(float(depth[0, 0, 0]), 1.0, places=6)

    def test_exactly_half_invalid_depth_keeps_window(self):
        self.make_recording(
            "rec_half", [index / 15.0 for index in range(35)],
            depth_zero_fraction=0.5)
        result = self.build()
        self.assertGreater(result["phase1_samples"], 0)
        self.assertEqual(result["rejected"].get("invalid_depth", 0), 0)

    def test_over_half_invalid_depth_rejects_window(self):
        self.make_recording(
            "rec_over_half", [index / 15.0 for index in range(35)],
            depth_zero_fraction=0.51)
        result = self.build()
        self.assertEqual(result["phase1_samples"], 0)
        self.assertGreater(result["rejected"].get("invalid_depth", 0), 0)

    def test_mostly_invalid_depth_rejected(self):
        self.make_recording(
            "rec_all_zero", [index / 15.0 for index in range(35)],
            depth_value=0)
        result = self.build()
        self.assertEqual(result["phase1_samples"], 0)
        self.assertFalse(result["published"])
        self.assertGreater(result["rejected"].get("invalid_depth", 0), 0)

    def test_load_depth_reports_invalid_fraction(self):
        from wam_dataset.build import _load_depth
        image = np.full((96, 160), 5000, dtype=np.uint16)
        image.ravel()[:int(image.size * 0.6)] = 0
        path = Path(self.tmp.name) / "mostly_invalid.png"
        self._write_native_depth(path, image)
        _, fraction = _load_depth(path)
        self.assertAlmostEqual(fraction, 0.6, delta=0.02)

    def test_load_depth_supports_npz(self):
        from wam_dataset.build import _load_depth
        image = np.full((96, 160), 5000, dtype=np.uint16)
        path = Path(self.tmp.name) / "depth.npz"
        np.savez_compressed(path, depth=image)
        depth01, fraction = _load_depth(path)
        self.assertAlmostEqual(float(depth01[0, 0]), 0.25, places=6)
        self.assertEqual(fraction, 0.0)

    def test_motion_reads_numpy_state_arrays(self):
        from wam_dataset.build import _motion
        frame = {
            "raw_state_position": np.zeros(3),
            "raw_state_velocity": np.asarray([1.0, 2.0, 3.0]),
            "raw_state_acceleration": np.asarray([4.0, 5.0, 6.0]),
            "raw_state_jerk": np.asarray([7.0, 8.0, 9.0]),
        }
        candidates = [{"frame": frame, "time": 0.0}]
        velocity, acceleration, jerk = _motion(
            candidates, 0, np.asarray([0]))
        np.testing.assert_allclose(velocity, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(acceleration, [4.0, 5.0, 6.0])
        np.testing.assert_allclose(jerk, [7.0, 8.0, 9.0])

    def test_load_depth_supports_npy_index(self):
        from wam_dataset.build import _load_depth
        array = np.stack([
            np.full((96, 160), 5000, dtype=np.uint16),
            np.full((96, 160), 10000, dtype=np.uint16),
        ])
        path = Path(self.tmp.name) / "depth.npy"
        np.save(path, array)
        depth01, fraction = _load_depth(path, 1)
        self.assertAlmostEqual(float(depth01[0, 0]), 0.5, places=6)
        self.assertEqual(fraction, 0.0)

    def test_valid_area_weight_at_half_keeps_valid_mean(self):
        from wam_dataset.build import _load_depth
        image = np.full((480, 640), 4000, dtype=np.uint16)
        image[48:432:4, :] = 0
        image[49:432:4, :] = 0
        path = Path(self.tmp.name) / "half_valid.png"
        self._write_native_depth(path, image)
        depth01, fraction = _load_depth(path)
        self.assertAlmostEqual(float(depth01[0, 0]), 0.2, places=6)
        self.assertEqual(fraction, 0.0)

    def test_valid_area_weight_below_half_fills_max(self):
        from wam_dataset.build import _load_depth
        image = np.full((480, 640), 4000, dtype=np.uint16)
        image[48:432:4, :] = 0
        image[49:432:4, :] = 0
        image[50:432:4, 0::4] = 0
        path = Path(self.tmp.name) / "below_half_valid.png"
        self._write_native_depth(path, image)
        depth01, fraction = _load_depth(path)
        self.assertAlmostEqual(float(depth01[0, 0]), 1.0, places=6)
        self.assertEqual(fraction, 1.0)

    def test_non_integer_partial_invalid_area_weights(self):
        from wam_dataset.build import _load_depth
        image = np.full((720, 1280), 4000, dtype=np.uint16)
        image[:, 41::2] = 0
        path = Path(self.tmp.name) / "non_integer_partial.png"
        self._write_native_depth(path, image)
        depth01, fraction = _load_depth(path)
        expected = np.tile([0.2, 0.2, 1.0, 1.0], 40)
        np.testing.assert_allclose(
            depth01, np.tile(expected, (96, 1)), atol=1e-6)
        self.assertEqual(fraction, 0.5)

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
        meta_path = rec_dir / "meta.json"
        meta_path.write_text(
            meta_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        second = self.build()
        self.assertNotEqual(first["export_id"], second["export_id"])
        self.assertNotEqual(first["output_dir"], second["output_dir"])

    def test_unverified_render_pose_rejects_windows(self):
        self.make_recording(
            "rec_unverified", [index / 15.0 for index in range(61)],
            unverified_indices={3})
        result = self.build()
        self.assertGreater(
            result["rejected"].get("unverified_render_pose", 0), 0)
        export = Path(result["output_dir"])
        manifest = validate_dataset(export)
        samples = np.load(export / manifest["clips"][0]["samples"])
        self.assertGreater(len(samples["sample_ids"]), 0)
        self.assertFalse(np.any(samples["frame_indices"] == 3))

    def test_all_unverified_new_recording_not_published(self):
        indices = set(range(35))
        self.make_recording(
            "rec_unverified_all", [index / 15.0 for index in range(35)],
            unverified_indices=indices)
        result = self.build()
        self.assertFalse(result["published"])
        self.assertEqual(result["phase1_samples"], 0)
        self.assertGreater(
            result["rejected"].get("unverified_render_pose", 0), 0)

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


class PreprocessingRevisionTests(BuildTestBase):
    def _old_export_id(self, recording_dir, config):
        digest = hashlib.sha256()
        digest.update(SCHEMA_VERSION.encode("utf-8"))
        digest.update(json.dumps(
            config, sort_keys=True, default=str).encode("utf-8"))
        manifest = json.loads(
            (recording_dir / "recording.json").read_text(encoding="utf-8"))
        digest.update(str(manifest["recording_id"]).encode("utf-8"))
        for path in sorted(recording_dir.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(recording_dir).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(
                hashlib.sha256(path.read_bytes()).hexdigest().encode("utf-8"))
        return "exp_%s" % digest.hexdigest()[:16]

    def test_manifest_and_digest_include_revision(self):
        self.make_recording(
            "rec_revision", [index / 15.0 for index in range(25)])
        first = self.build()
        export = Path(first["output_dir"])
        manifest = json.loads(
            (export / "dataset.json").read_text(encoding="utf-8"))
        preprocessing = manifest["preprocessing"]
        self.assertEqual(preprocessing["revision"], PREPROCESSING_REVISION)
        self.assertEqual(preprocessing["depth_crop"], "center_to_5x3")
        self.assertEqual(preprocessing["depth_resample"], "area_coverage")
        self.assertEqual(preprocessing["max_depth_m"], 20.0)
        self.assertEqual(preprocessing["min_valid_area_weight"], 0.5)
        self.assertEqual(preprocessing["max_invalid_fraction"], 0.5)
        self.assertNotIn("allow_legacy_assumed", preprocessing)

        with mock.patch(
                "wam_dataset.build.PREPROCESSING_REVISION", "test-rev"):
            second = self.build()
        self.assertNotEqual(first["export_id"], second["export_id"])
        self.assertFalse(second["reused"])

        third = self.build()
        self.assertEqual(third["export_id"], first["export_id"])
        self.assertTrue(third["reused"])

    def test_existing_package_with_wrong_preprocessing_is_not_reused(self):
        self.make_recording(
            "rec_wrong_pre", [index / 15.0 for index in range(25)])
        first = self.build()
        export = Path(first["output_dir"])
        manifest_path = export / "dataset.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["preprocessing"]["revision"] = "other-revision"
        manifest_path.write_text(
            json.dumps(payload, sort_keys=True), encoding="utf-8")
        with self.assertRaises(BuildError) as caught:
            self.build()
        self.assertEqual(caught.exception.reason, "export_exists_invalid")

    def test_old_package_without_revision_is_not_reused(self):
        rec_dir = self.make_recording(
            "rec_old", [index / 15.0 for index in range(25)])
        current = self.build()
        export = Path(current["output_dir"])
        old_id = self._old_export_id(
            rec_dir, {"phases": [1], "v_cmd_mps": None})
        self.assertNotEqual(old_id, current["export_id"])

        old_dir = self.output / old_id
        shutil.copytree(export, old_dir)
        manifest_path = old_dir / "dataset.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload.pop("preprocessing", None)
        manifest_path.write_text(
            json.dumps(payload, sort_keys=True), encoding="utf-8")
        shutil.rmtree(export)

        rebuilt = self.build()
        self.assertEqual(rebuilt["export_id"], current["export_id"])
        self.assertFalse(rebuilt["reused"])
        self.assertTrue(old_dir.is_dir())
        validate_dataset(old_dir)


if __name__ == "__main__":
    unittest.main()
