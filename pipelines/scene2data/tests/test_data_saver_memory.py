import importlib.util
import json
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
        kwargs = {} if max_bytes is None else {"max_bytes": max_bytes}
        saver.sample = SampleBuffer(record_color, record_depth, **kwargs)
        saver.wam_enabled = False
        saver.wam_metadata = {}
        saver.wam_events = []
        saver.wam_frames = []
        saver.wam_lock = threading.Lock()
        saver.sample_failed = False
        saver.sample_finalized = False
        saver._finalize_lock = threading.Lock()
        saver._writer_thread = None
        saver.frame_queue = queue.Queue()
        saver._write_done_event = threading.Event()
        saver.exit_status = 0
        saver.recording = True
        saver.completed_recordings = 0
        saver.interrupted_while_recording = False
        saver._camera_info = {}
        saver._effective_goal_id = None
        saver._goal_seq = 0
        saver._last_raw_goal_id = None
        saver.lock = threading.Lock()
        saver.keep_alive = False
        saver.capture_period = 1.0 / 30
        saver.max_extra_frames = 5
        saver.reached_delay = 0.5
        saver.reached_target = False
        saver.extra_frames_count = 0
        saver.extra_frame_timer = None
        saver.target = None
        saver.target_count = 0
        saver.frame_counters = {"camera0": 0}
        return saver

    def frame_item(self, index=0, timestamp=0.0):
        depth = np.full((4, 5), 5000, dtype=np.uint16)
        state = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 0.0)
        quat = (1.0, 0.0, 0.0, 0.0)
        stamp_ns = int(round(timestamp * 1e9))
        meta = {
            "rgb_stamp_ns": stamp_ns,
            "depth_stamp_ns": stamp_ns,
            "state_stamp_ns": stamp_ns,
            "render_pose_stamp_ns": stamp_ns,
            "render_pose_id": "1",
            "state_source": "odom",
            "render_state_source": "pose_seq",
            "render_pose_verified": True,
            "position": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "orientation_order": "xyzw",
            "velocity": [0.0, 0.0, 0.0],
            "acceleration": None,
            "jerk": None,
            "sync_error_ns": 0,
            "valid": True,
        }
        return ("camera0", None, depth, timestamp, state, quat, meta)

    def test_data_saver_uses_sample_buffer_and_no_frame_files(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        self.assertIn("SampleBuffer", text)
        self.assertNotIn("targets.csv", text)
        self.assertNotIn("cv2.imwrite", text)
        self.assertNotIn("np.savez_compressed", text)
        self.assertNotIn('"data.csv"', text)

    def test_data_saver_writes_wam_after_arrays(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        finalize_body = text.split(
            "def _finalize_sample", 1)[1].split("\n    def ", 1)[0]
        self.assertLess(
            finalize_body.index("self.sample.finalize"),
            finalize_body.index("self._write_wam_recording"),
        )
        self.assertIn(
            "WamRecorder(Path(self.output_dir), self.wam_metadata)", text)
        self.assertIn('"depth": "depth.npy"', text)
        self.assertIn('"depth_index"', text)
        self.assertIn('"rgb": "rgb.npy"', text)
        self.assertIn('"rgb_index"', text)
        self.assertNotIn('"pose.npy"', text)

    def test_finalize_with_wam_off_writes_arrays_and_goal_events(self):
        saver = self.new_saver()
        saver._record_event({
            "event": "goal",
            "stamp_ns": 1,
            "details": {
                "goal_id": "g1",
                "source": "raw",
                "position": [1.0, 2.0, 3.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "orientation_order": "xyzw",
                "effective": True,
            },
        })
        saver._write_frame(self.frame_item())
        self.assertTrue(saver._finalize_sample())
        self.assertTrue((self.root / "state.npy").is_file())
        self.assertTrue((self.root / "meta.json").is_file())
        self.assertTrue((self.root / "events.jsonl").is_file())
        self.assertFalse((self.root / "recording.json").exists())
        self.assertEqual(saver.sample.frame_count, 0)
        events = [
            json.loads(line) for line in
            (self.root / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[0]["details"]["goal_id"], "g1")

    def test_finalize_with_wam_on_writes_recording(self):
        saver = self.new_saver()
        saver.wam_enabled = True
        saver.wam_metadata = {"scene": "scene_a"}
        saver._write_frame(self.frame_item())
        self.assertTrue(saver._finalize_sample())
        recording = json.loads(
            (self.root / "recording.json").read_text(encoding="utf-8"))
        self.assertTrue(recording["closed"])
        frame = json.loads(
            (self.root / "frames.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(frame["depth"], "depth.npy")
        self.assertEqual(frame["depth_index"], 0)
        self.assertIsNone(frame["rgb"])

    def test_finalize_is_idempotent(self):
        saver = self.new_saver()
        saver._write_frame(self.frame_item())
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
        saver._writer_thread = AliveThread()
        self.assertFalse(saver._finalize_sample())
        self.assertTrue(saver.sample_failed)
        self.assertFalse((self.root / "state.npy").exists())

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

    def test_wam_recording_failure_marks_failed(self):
        saver = self.new_saver()
        saver.wam_enabled = True
        saver.wam_metadata = {"scene": "scene_a"}
        saver._write_frame(self.frame_item())
        with mock.patch.object(
                data_saver, "WamRecorder", side_effect=RuntimeError("boom")):
            self.assertFalse(saver._finalize_sample())
        self.assertTrue(saver.sample_failed)
        self.assertFalse(saver.sample_finalized)

    def test_expert_horizon_uses_plan_coverage(self):
        saver = self.new_saver()
        saver._record_expert({
            "piece_num_pos": 1,
            "order_pos": 7,
            "start_WT_pos": {"sec": 0, "nsec": 0},
            "time_pos": [3.0],
            "coef_pos_x": [0.0] * 6 + [2.0, 0.0],
            "coef_pos_y": [0.0] * 8,
            "coef_pos_z": [0.0] * 8,
        }, 0)
        saver._write_frame(self.frame_item())
        self.assertTrue(saver._finalize_sample())
        with np.load(self.root / "expert.npz") as expert:
            self.assertTrue(bool(expert["valid"][0]))
            self.assertAlmostEqual(float(expert["horizon_s"][0]), 3.0,
                                   places=6)

    def test_meta_records_actual_camera_pitch(self):
        saver = self.new_saver()
        saver._camera_info = {"depth": {
            "K": [1.0] * 9, "D": [], "R": [], "P": [],
            "width": 640, "height": 480,
        }}
        saver._write_frame(self.frame_item())
        self.assertTrue(saver._finalize_sample())
        meta = json.loads((self.root / "meta.json").read_text())
        self.assertEqual(meta["camera"]["pitch_deg"], 0.0)
        self.assertEqual(meta["camera"]["pitch_source"],
                         "identity_extrinsics")

    def test_measured_fps_ignores_cycle_gap(self):
        first = np.arange(0.0, 1.5, 1.0 / 30.0)
        second = first + 5.0
        fps = data_saver._measured_fps(np.concatenate([first, second]))
        self.assertAlmostEqual(fps, 30.0, delta=0.1)

    def test_multiple_continuous_cycles_keep_one_sample(self):
        saver = self.new_saver()

        def pose(x):
            return types.SimpleNamespace(
                x=x, y=0.0, z=0.0, w=1.0)

        saver.record_targets(
            [{"position": pose(1.0), "orientation": pose(0.0)}], 0.0)
        saver.record_targets(
            [{"position": pose(2.0), "orientation": pose(0.0)}], 1.0)
        saver._write_frame(self.frame_item(0, 0.0))
        saver._write_frame(self.frame_item(1, 1.0 / 30))
        self.assertTrue(saver._finalize_sample())
        self.assertEqual(
            np.load(self.root / "state.npy", mmap_mode="r").shape, (2, 12))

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

        self.assertTrue(saver._finalize_sample())
        self.assertTrue((self.root / "state.npy").is_file())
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


if __name__ == "__main__":
    unittest.main()
