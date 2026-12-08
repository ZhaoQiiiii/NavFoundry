import importlib.util
import json
import os
import queue
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "data_collection"
sys.path.insert(0, str(TOOLS))
DATA_SAVER = TOOLS / "data_saver.py"


def _module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _install_stubs():
    if "rospy" in sys.modules:
        return

    class FakeTime:
        @classmethod
        def now(cls):
            return cls()

        def to_sec(self):
            return 0.0

        def to_nsec(self):
            return 0

        def to_ns(self):
            return 0

    class FakeDuration:
        def __init__(self, *args):
            pass

    def signal_shutdown(*args, **kwargs):
        pass

    rospy = _module(
        "rospy", logerr=lambda *a, **k: None,
        loginfo=lambda *a, **k: None, logwarn=lambda *a, **k: None,
        signal_shutdown=signal_shutdown, Time=FakeTime,
        Duration=FakeDuration, Subscriber=lambda *a, **k: None,
        init_node=lambda *a, **k: None, spin=lambda *a, **k: None,
        ROSInterruptException=RuntimeError, Timer=lambda *a, **k: None,
    )

    class Subscriber:
        def __init__(self, *args, **kwargs):
            pass

    class Synchronizer:
        def __init__(self, *args, **kwargs):
            pass

        def registerCallback(self, callback):
            self.callback = callback

    _module("message_filters", Subscriber=Subscriber,
            ApproximateTimeSynchronizer=Synchronizer)

    class Bridge:
        def imgmsg_to_cv2(self, msg, encoding):
            return np.zeros((4, 5, 3), dtype=np.uint8)

        def compressed_imgmsg_to_cv2(self, msg, encoding):
            return np.zeros((4, 5, 3), dtype=np.uint8)

    _module("cv_bridge", CvBridge=Bridge)

    for package in ("geometry_msgs", "nav_msgs", "sensor_msgs", "std_msgs"):
        _module(package)
        _module(package + ".msg")
    _module("geometry_msgs.msg", PoseStamped=type("PoseStamped", (), {}))
    _module("nav_msgs.msg", Odometry=type("Odometry", (), {}),
            Path=type("Path", (), {}))
    _module("sensor_msgs.msg",
            CameraInfo=type("CameraInfo", (), {}),
            CompressedImage=type("CompressedImage", (), {}),
            Image=type("Image", (), {}))
    _module("std_msgs.msg", Bool=type("Bool", (), {}))
    return rospy


def load_data_saver():
    _install_stubs()
    spec = importlib.util.spec_from_file_location(
        "scene2data_data_saver", DATA_SAVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


data_saver = load_data_saver()
SampleBuffer = data_saver.SampleBuffer


class DataSaverMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def new_saver(self, record_color=False, record_depth=True,
                  max_bytes=None):
        saver = data_saver.DataSaver.__new__(data_saver.DataSaver)
        saver.output_dir = str(self.root)
        saver.record_color = record_color
        saver.record_depth = record_depth
        saver.depth_size = None
        kwargs = {} if max_bytes is None else {"max_bytes": max_bytes}
        saver.sample = SampleBuffer(record_color, record_depth, **kwargs)
        saver.sample_failed = False
        saver.sample_finalized = False
        saver._finalize_lock = threading.Lock()
        saver._writer_thread = None
        saver.frame_queue = queue.Queue()
        saver._write_done_event = threading.Event()
        saver.exit_status = 0
        saver.recording = False
        saver.goal_pose = None
        saver.goal_source = None
        saver.goal_cycle_stamp_ns = None
        saver.goal_stamp_ns = None
        saver.goal_frozen = False
        saver.capture_complete = False
        saver.completed_recordings = 0
        saver.interrupted_while_recording = False
        saver._camera_info = {}
        saver.lock = threading.RLock()
        saver.keep_alive = False
        saver.capture_period = 1.0 / 30
        saver.max_extra_frames = 5
        saver.reached_delay = 0.5
        saver.reached_target = False
        saver.reached_time = None
        saver.reached_frame_count = 0
        saver.extra_frame_timer = None
        saver.frame_counters = {"camera0": 0}
        saver.stamp_gates = {"camera0": data_saver.FrameStampGate()}
        saver.rgb_encoding = "Image"
        saver.depth_encoding = "Image"
        saver.bridge = types.SimpleNamespace(
            imgmsg_to_cv2=lambda msg, encoding: np.full(
                (4, 5), 5000, dtype=np.uint16))
        return saver

    def frame_item(self, index=0, timestamp=0.0):
        depth = np.full((4, 5), 5000, dtype=np.uint16)
        state = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 0.0)
        quat = (1.0, 0.0, 0.0, 0.0)
        return ("camera0", None, depth, timestamp, state, quat)

    def append_frame(self, saver, timestamp=1.0):
        saver.sample.append_frame(
            None, np.full((4, 5), 5000, dtype=np.uint16), timestamp,
            state=(0.0,) * 12, quat=(1.0, 0.0, 0.0, 0.0))

    @staticmethod
    def goal_msg(stamp_ns, x=0.0, frame_id="world"):
        return types.SimpleNamespace(
            header=types.SimpleNamespace(
                frame_id=frame_id,
                stamp=types.SimpleNamespace(to_nsec=lambda: stamp_ns)),
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=x, y=0.0, z=0.0),
                orientation=types.SimpleNamespace(
                    w=1.0, x=0.0, y=0.0, z=0.0)))

    @staticmethod
    def depth_msg(stamp_ns):
        return types.SimpleNamespace(
            header=types.SimpleNamespace(
                stamp=types.SimpleNamespace(to_nsec=lambda: stamp_ns)),
            encoding="16UC1")

    @staticmethod
    def odom_msg(stamp_ns, x=0.0):
        return types.SimpleNamespace(
            header=types.SimpleNamespace(
                stamp=types.SimpleNamespace(to_nsec=lambda: stamp_ns)),
            pose=types.SimpleNamespace(pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=x, y=0.0, z=0.0),
                orientation=types.SimpleNamespace(
                    w=1.0, x=0.0, y=0.0, z=0.0))),
            twist=types.SimpleNamespace(twist=types.SimpleNamespace(
                linear=types.SimpleNamespace(x=0.0, y=0.0, z=0.0))))

    @staticmethod
    def reached_msg(data):
        return types.SimpleNamespace(data=data)

    def prepare_camera(self, saver):
        saver._camera_info = {"depth": {
            "frame_id": "camera",
            "width": 5, "height": 4,
            "K": [1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0],
            "D": [0.0] * 5,
            "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "P": [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0,
                  0.0, 0.0, 1.0, 0.0],
        }}

    def prepare_completed_capture(self, saver):
        saver.goal_pose = {
            "position": [0.0, 0.0, 0.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
        }
        self.prepare_camera(saver)
        saver.capture_complete = True

    def test_data_saver_uses_sample_buffer_and_no_frame_files(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        self.assertIn("SampleBuffer", text)
        self.assertNotIn("targets.csv", text)
        self.assertNotIn("cv2.imwrite", text)
        self.assertNotIn("np.savez_compressed", text)
        self.assertNotIn('"data.csv"', text)

    def test_data_saver_has_no_wam_recorder(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        self.assertNotIn("WamRecorder", text)
        self.assertNotIn("recording.json", text)

    def test_finalize_writes_arrays_and_goal(self):
        saver = self.new_saver()
        self.prepare_completed_capture(saver)
        self.append_frame(saver, 1.0)
        self.assertTrue(saver._finalize_sample())
        self.assertTrue((self.root / "depth.npy").is_file())
        self.assertTrue((self.root / "trajectory.npz").is_file())
        self.assertTrue((self.root / "timestamps.npy").is_file())
        self.assertTrue((self.root / "goal.json").is_file())
        self.assertTrue((self.root / "meta.json").is_file())
        self.assertFalse((self.root / "events.jsonl").exists())
        self.assertEqual(saver.sample.frame_count, 0)

    def test_finalize_writes_goal_json(self):
        saver = self.new_saver()
        self.prepare_completed_capture(saver)
        saver.goal_pose = {
            "position": [1.0, 2.0, 3.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
        }
        self.append_frame(saver, 1.0)
        self.assertTrue(saver._finalize_sample())
        goal = json.loads((self.root / "goal.json").read_text())
        self.assertEqual(goal["frame"], "world")
        self.assertEqual(goal["position"], [1.0, 2.0, 3.0])
        self.assertEqual(goal["orientation"], [1.0, 0.0, 0.0, 0.0])

    def test_meta_has_only_data_fields(self):
        saver = self.new_saver()
        self.prepare_completed_capture(saver)
        self.append_frame(saver, 1.0)
        self.assertTrue(saver._finalize_sample())
        meta = json.loads((self.root / "meta.json").read_text())
        self.assertEqual(
            set(meta),
            {"camera", "depth_scale_m", "timestamps_unit", "fps",
             "state_frame", "orientation_order"})
        self.assertEqual(meta["depth_scale_m"], 0.001)
        self.assertEqual(meta["timestamps_unit"], "seconds")
        self.assertEqual(meta["orientation_order"], "wxyz")
        self.assertEqual(meta["state_frame"], "world")
        self.assertIsNone(meta["fps"])

    def test_timestamp_uses_depth_stamp(self):
        saver = self.new_saver()

        def stamp_msg(ns):
            return types.SimpleNamespace(header=types.SimpleNamespace(
                stamp=types.SimpleNamespace(to_nsec=lambda: ns)))

        timestamp = saver.sample_timestamp(stamp_msg(2_000_000_000))
        self.assertAlmostEqual(timestamp, 2.0)

    def test_finalize_writes_no_legacy_files(self):
        saver = self.new_saver()
        self.prepare_completed_capture(saver)
        self.append_frame(saver, 1.0)
        self.assertTrue(saver._finalize_sample())
        for name in ("state.npy", "quat.npy", "expert.npz", "events.jsonl",
                     "frames.jsonl", "recording.json", "README.txt"):
            self.assertFalse((self.root / name).exists(), name)

    def test_finalize_is_idempotent(self):
        saver = self.new_saver()
        self.prepare_completed_capture(saver)
        self.append_frame(saver, 1.0)
        self.assertTrue(saver._finalize_sample())
        self.assertTrue(saver._finalize_sample())
        self.assertTrue(saver.sample_finalized)

    def test_writer_drain_timeout_marks_failure(self):
        class AliveThread:
            def is_alive(self):
                return True

            def join(self, timeout=None):
                return None

        saver = self.new_saver()
        self.prepare_completed_capture(saver)
        saver._writer_thread = AliveThread()
        self.assertFalse(saver._finalize_sample())
        self.assertTrue(saver.sample_failed)
        self.assertFalse((self.root / "depth.npy").exists())

    def test_buffer_overflow_after_valid_frame_never_publishes(self):
        saver = self.new_saver(max_bytes=10)
        thread = threading.Thread(target=saver.writer_loop)
        saver._writer_thread = thread
        thread.start()
        saver.frame_queue.put(self.frame_item())
        thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive())
        self.assertTrue(saver.sample_failed)
        self.assertFalse(saver._finalize_sample())
        self.assertFalse((self.root / "depth.npy").exists())

    def test_meta_records_identity_extrinsics(self):
        saver = self.new_saver()
        self.prepare_completed_capture(saver)
        self.append_frame(saver, 1.0)
        self.assertTrue(saver._finalize_sample())
        meta = json.loads((self.root / "meta.json").read_text())
        self.assertEqual(meta["camera"]["pitch_deg"], 0.0)
        self.assertEqual(meta["camera"]["pitch_source"],
                         "identity_extrinsics")
        self.assertEqual(meta["camera"]["frame_id"], "camera")

    def test_measured_fps_ignores_cycle_gap(self):
        first = np.arange(0.0, 1.5, 1.0 / 30.0)
        second = first + 5.0
        fps = data_saver._measured_fps(np.concatenate([first, second]))
        self.assertAlmostEqual(fps, 30.0, delta=0.1)

    def test_first_goal_starts_recording(self):
        saver = self.new_saver()
        self.assertFalse(saver.recording)
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        self.assertTrue(saver.recording)
        thread = threading.Thread(target=saver.writer_loop, daemon=True)
        saver._writer_thread = thread
        thread.start()
        saver.sync_callback(
            None, self.depth_msg(1_000_000_000),
            self.odom_msg(1_000_000_000), "camera0")
        deadline = time.time() + 5.0
        while saver.sample.frame_count < 1 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(saver.sample.frame_count, 1)
        saver.frame_queue.put(None)
        thread.join(2.0)

    def test_adjusted_goal_survives_late_raw(self):
        saver = self.new_saver()
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        saver.adjusted_goal_callback(self.goal_msg(1_100_000_000, x=1.5))
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        self.assertEqual(saver.goal_pose["position"][0], 1.5)

        saver = self.new_saver()
        saver.adjusted_goal_callback(self.goal_msg(1_100_000_000, x=1.5))
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        self.assertEqual(saver.goal_pose["position"][0], 1.5)

    def test_new_waypoint_replaces_previous_goal(self):
        saver = self.new_saver()
        saver.keep_alive = True
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        saver.adjusted_goal_callback(self.goal_msg(1_100_000_000, x=1.5))
        saver.raw_goal_callback(self.goal_msg(2_000_000_000, x=2.0))
        saver.adjusted_goal_callback(self.goal_msg(1_500_000_000, x=9.0))
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        self.assertEqual(saver.goal_pose["position"][0], 2.0)

    def test_goal_is_frozen_after_finalization(self):
        saver = self.new_saver()
        self.prepare_completed_capture(saver)
        self.append_frame(saver, 1.0)
        self.assertTrue(saver._finalize_sample())
        saver.raw_goal_callback(self.goal_msg(3_000_000_000, x=5.0))
        saver.adjusted_goal_callback(self.goal_msg(3_100_000_000, x=6.0))
        self.assertEqual(saver.goal_pose["position"], [0.0, 0.0, 0.0])
        self.assertFalse(saver.recording)

    def test_shutdown_before_reached_fails(self):
        saver = self.new_saver()
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        self.append_frame(saver, 1.0)
        saver.shutdown()
        self.assertFalse(saver.sample_finalized)
        self.assertNotEqual(saver.exit_status, 0)
        self.assertFalse((self.root / "goal.json").exists())
        self.assertFalse((self.root / "record.json").exists())

    def test_false_reached_does_not_complete(self):
        saver = self.new_saver()
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        saver.reached_callback(self.reached_msg(False))
        self.assertFalse(saver.reached_target)
        self.assertFalse(saver.capture_complete)

    def test_continuous_shutdown_after_completion_succeeds(self):
        saver = self.new_saver()
        saver.keep_alive = True
        saver.max_extra_frames = 1
        saver.reached_delay = 0.0
        self.prepare_camera(saver)
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        self.append_frame(saver, 0.0)
        saver.reached_callback(self.reached_msg(True))
        self.append_frame(saver, 1.0 / 30)
        saver.extra_frame_tick(None)
        self.assertTrue(saver.capture_complete)
        saver.shutdown()
        self.assertTrue(saver.sample_finalized)
        self.assertEqual(saver.exit_status, 0)
        with np.load(self.root / "trajectory.npz") as data:
            self.assertEqual(data["p"].shape, (2, 3))
        self.assertTrue((self.root / "goal.json").is_file())
        self.assertTrue((self.root / "meta.json").is_file())

    def test_timer_without_tail_frames_cannot_complete(self):
        saver = self.new_saver()
        saver.keep_alive = True
        saver.max_extra_frames = 1
        saver.reached_delay = 0.0
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        self.append_frame(saver, 0.0)
        saver.reached_callback(self.reached_msg(True))
        saver.extra_frame_tick(None)
        self.assertFalse(saver.capture_complete)

    def test_invalid_depth_stamp_has_no_fallback(self):
        invalid_depth = [
            types.SimpleNamespace(
                header=types.SimpleNamespace(stamp=None),
                encoding="16UC1"),
            types.SimpleNamespace(encoding="16UC1"),
            self.depth_msg(0),
            types.SimpleNamespace(
                header=types.SimpleNamespace(stamp=types.SimpleNamespace(
                    to_nsec=lambda: float("nan"))),
                encoding="16UC1"),
        ]
        for depth in invalid_depth:
            with self.subTest(depth=depth):
                saver = self.new_saver()
                saver.raw_goal_callback(
                    self.goal_msg(1_000_000_000, x=1.0))
                saver.sync_callback(
                    None, depth, self.odom_msg(2_000_000_000), "camera0")
                self.assertEqual(saver.frame_queue.qsize(), 0)

    def test_sync_error_over_twenty_ms_is_rejected(self):
        saver = self.new_saver()
        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        saver.sync_callback(
            None, self.depth_msg(1_000_000_000),
            self.odom_msg(1_030_000_000), "camera0")
        self.assertEqual(saver.frame_queue.qsize(), 0)
        saver.sync_callback(
            None, self.depth_msg(2_000_000_000),
            self.odom_msg(2_010_000_000), "camera0")
        self.assertEqual(saver.frame_queue.qsize(), 1)
        item = saver.frame_queue.get()
        self.assertAlmostEqual(item[3], 2.0)

    def test_missing_camera_or_goal_fails_finalization(self):
        saver = self.new_saver()
        saver.capture_complete = True
        self.append_frame(saver, 1.0)
        self.assertFalse(saver._finalize_sample())
        self.assertFalse((self.root / "goal.json").exists())
        self.assertFalse((self.root / "meta.json").exists())

        saver = self.new_saver()
        self.prepare_camera(saver)
        saver.capture_complete = True
        self.append_frame(saver, 1.0)
        self.assertFalse(saver._finalize_sample())
        self.assertFalse((self.root / "goal.json").exists())
        self.assertFalse((self.root / "meta.json").exists())

        saver = self.new_saver()
        saver.goal_pose = {
            "position": [0.0, 0.0, 0.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
        }
        saver.capture_complete = True
        self.append_frame(saver, 1.0)
        self.assertFalse(saver._finalize_sample())
        self.assertFalse((self.root / "meta.json").exists())
        self.assertNotEqual(saver.exit_status, 0)

    def test_meta_or_goal_write_failure_fails_sample(self):
        real_replace = os.replace
        for target in ("meta.json", "goal.json"):
            with self.subTest(target=target):
                saver = self.new_saver()
                self.prepare_completed_capture(saver)
                self.append_frame(saver, 1.0)

                def failing_replace(src, dst, target=target):
                    if str(dst).endswith(target):
                        raise OSError("boom")
                    return real_replace(src, dst)

                with mock.patch.object(
                        data_saver.os, "replace",
                        side_effect=failing_replace):
                    self.assertFalse(saver._finalize_sample())
                self.assertTrue(saver.sample_failed)
                self.assertFalse(saver.sample_finalized)
                self.assertNotEqual(saver.exit_status, 0)
                self.assertFalse((self.root / "record.json").exists())

    def test_multiple_continuous_cycles_keep_one_sample(self):
        saver = self.new_saver()
        saver.output_dir = str(self.root / "sample")
        Path(saver.output_dir).mkdir()
        saver.keep_alive = True
        saver.max_extra_frames = 1
        saver.reached_delay = 0.0
        self.prepare_camera(saver)

        saver.raw_goal_callback(self.goal_msg(1_000_000_000, x=1.0))
        self.append_frame(saver, 0.0)
        saver.reached_callback(self.reached_msg(True))
        self.append_frame(saver, 1.0 / 30)
        saver.extra_frame_tick(None)
        self.assertTrue(saver.capture_complete)
        self.assertTrue((self.root / "sample.cycle_done").is_file())

        saver.raw_goal_callback(self.goal_msg(2_000_000_000, x=2.0))
        self.assertFalse(saver.capture_complete)
        self.append_frame(saver, 2.0)
        saver.reached_callback(self.reached_msg(True))
        self.append_frame(saver, 2.0 + 1.0 / 30)
        saver.extra_frame_tick(None)
        self.assertTrue(saver.capture_complete)

        saver.shutdown()
        self.assertTrue(saver.sample_finalized)
        self.assertEqual(saver.exit_status, 0)
        with np.load(Path(saver.output_dir) / "trajectory.npz") as data:
            self.assertEqual(data["p"].shape, (4, 3))

    def test_late_frame_after_finalize_does_not_fail_shutdown(self):
        saver = self.new_saver()
        saver._writer_thread = threading.Thread(
            target=saver.writer_loop, daemon=True)
        saver._writer_thread.start()
        saver.frame_queue.put(self.frame_item(0, 1.0))
        deadline = time.time() + 5.0
        while saver.sample.frame_count < 1 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(saver.sample.frame_count, 1)

        self.prepare_completed_capture(saver)
        self.assertTrue(saver._finalize_sample())
        self.assertTrue((self.root / "trajectory.npz").is_file())
        self.assertTrue((self.root / "depth.npy").is_file())

        # finalize 之后仍在处理中的 sync_callback 可能再入队一帧。
        saver.frame_queue.put(self.frame_item(1, 2.0))
        saver.shutdown()

        self.assertEqual(saver.exit_status, 0)

    def test_stop_accepting_frames_waits_for_inflight_callback(self):
        saver = self.new_saver()
        producer_started = threading.Event()
        release_producer = threading.Event()

        def in_flight_callback():
            with saver.lock:
                producer_started.set()
                release_producer.wait(2.0)

        producer = threading.Thread(target=in_flight_callback)
        producer.start()
        self.assertTrue(producer_started.wait(1.0))

        stopper = threading.Thread(target=saver._stop_accepting_frames)
        stopper.start()
        time.sleep(0.05)
        self.assertTrue(stopper.is_alive(),
                        "停止接收帧必须等待在途生产者退出临界区")

        release_producer.set()
        producer.join(2.0)
        stopper.join(2.0)
        self.assertFalse(stopper.is_alive())
        self.assertFalse(saver.recording)


class DepthResizeTests(unittest.TestCase):
    def test_resize_depth_downsample_preserves_constant(self):
        depth = np.full((480, 640), 5000, dtype=np.uint16)
        result = data_saver.resize_depth(depth, 160, 96)
        self.assertEqual(result.shape, (96, 160))
        self.assertEqual(result.dtype, np.uint16)
        self.assertTrue(np.all(result == 5000))

    def test_resize_depth_nearest_fallback(self):
        depth = np.arange(20, dtype=np.uint16).reshape(4, 5)
        result = data_saver.resize_depth(depth, 3, 3)
        self.assertEqual(result.shape, (3, 3))
        self.assertEqual(result.dtype, np.uint16)

    def test_resize_camera_scales_intrinsics_and_projection(self):
        camera = {
            "frame_id": "camera",
            "width": 640, "height": 480,
            "K": [618.6, 0.0, 320.0, 0.0, 618.6, 240.0, 0.0, 0.0, 1.0],
            "D": [0.0] * 5,
            "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "P": [618.6, 0.0, 320.0, 0.0, 0.0, 618.6, 240.0, 0.0,
                  0.0, 0.0, 1.0, 0.0],
        }
        result = data_saver.resize_camera(camera, 160, 96)
        self.assertEqual((result["width"], result["height"]), (160, 96))
        expected_k = [154.65, 0.0, 80.0, 0.0, 123.72, 48.0, 0.0, 0.0, 1.0]
        expected_p = [154.65, 0.0, 80.0, 0.0, 0.0, 123.72, 48.0, 0.0,
                      0.0, 0.0, 1.0, 0.0]
        for actual, expected in zip(result["K"], expected_k):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(result["P"], expected_p):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(result["D"], camera["D"])
        self.assertEqual(result["R"], camera["R"])

    def test_sync_callback_resizes_depth_to_target_size(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)

        class Harness(DataSaverMemoryTests):
            pass

        harness = Harness()
        harness.root = root
        saver = harness.new_saver()
        saver.depth_size = (3, 3)
        saver.recording = True
        saver.sync_callback(
            None,
            harness.depth_msg(1_000_000_000),
            harness.odom_msg(1_000_000_000),
            "camera0",
        )
        item = saver.frame_queue.get_nowait()
        self.assertEqual(item[2].shape, (3, 3))
        self.assertEqual(item[2].dtype, np.uint16)

    def test_write_meta_scales_camera_to_depth_size(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)

        class Harness(DataSaverMemoryTests):
            pass

        harness = Harness()
        harness.root = root
        saver = harness.new_saver()
        saver.output_dir = str(root)
        saver.depth_size = (3, 3)
        saver._camera_info = {"depth": {
            "frame_id": "camera",
            "width": 5, "height": 4,
            "K": [1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0],
            "D": [0.0] * 5,
            "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "P": [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0,
                  0.0, 0.0, 1.0, 0.0],
        }}
        np.save(root / "timestamps.npy",
                np.array([0.0, 1.0 / 30.0], dtype=np.float64))
        saver._write_meta(None)
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["camera"]["width"], 3)
        self.assertEqual(meta["camera"]["height"], 3)
        expected_k = [0.6, 0.0, 1.2, 0.0, 0.75, 1.5, 0.0, 0.0, 1.0]
        for actual, expected in zip(meta["camera"]["K"], expected_k):
            self.assertAlmostEqual(actual, expected, places=6)


if __name__ == "__main__":
    unittest.main()
