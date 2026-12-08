#!/usr/bin/env python3

import copy
import json
import math
import os
import queue
import signal
import sys
import threading
from pathlib import Path

TOOLS_ROOT = Path(__file__).resolve().parents[1]
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from wam_dataset.trajectory import plan_ctrl_world

import message_filters
import numpy as np
import rospy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as RosPath
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Bool

try:
    from quadrotor_msgs.msg import PolynomialTrajectory, PositionCommand
except ImportError:  # pragma: no cover - message package may be absent
    PolynomialTrajectory = None
    PositionCommand = None

from capture_config import load_capture_flags
from sample_buffer import SampleBuffer, SampleBufferFull
from stamp_gate import FrameStampGate
from wam_recorder import WamRecorder

SAMPLE_SCHEMA = "zero-foundry/sample-v1"


class DataSaver:
    def __init__(self, output_dir):
        self.keep_alive = "--keep-alive" in sys.argv
        self.record_color, self.record_depth = load_capture_flags()
        if not self.record_color and not self.record_depth:
            raise RuntimeError(
                "RECORD_COLOR 和 RECORD_DEPTH 不能同时为 false")

        self.capture_fps = int(os.environ.get("CAPTURE_FPS", "30"))
        self.capture_period = 1.0 / self.capture_fps

        self.extra_frames_count = 0
        self.max_extra_frames = 5
        self.reached_delay = 0.5
        self.output_dir = output_dir
        self.odom_topic = "/super/sim/lidar_slam/odom"

        self.sample = SampleBuffer(self.record_color, self.record_depth)
        self.wam_enabled = os.environ.get("WAM_RECORD", "0") == "1"
        self.wam_metadata = {}
        if self.wam_enabled:
            try:
                self.wam_metadata = json.loads(os.environ.get(
                    "WAM_RECORD_METADATA", "{}"))
            except ValueError as exc:
                raise RuntimeError(
                    "WAM_RECORD_METADATA 不是合法 JSON: %s" % exc)
        self.wam_events = []
        self.wam_frames = []
        self.wam_lock = threading.Lock()

        self.sample_finalized = False
        self.sample_failed = False
        self._finalize_lock = threading.Lock()

        self._latest_reference = None
        self._camera_info = {}
        self._goal_seq = 0
        self._last_raw_goal_id = None
        self._effective_goal_id = None

        self.recording = False
        self.start_recording_time = None
        self.last_recording_time = None

        self.cam_names = {"camera0": "前"}
        self.stamp_gates = {
            cam_id: FrameStampGate() for cam_id in self.cam_names}
        self.frame_counters = {"camera0": 0}
        self.image_save_interval = 1

        # 可重入：SIGTERM 处理器可能在主线程正持锁时关闭接收。
        self.lock = threading.RLock()
        self.bridge = CvBridge()

        self.target = None
        self.target_count = 0
        self.reached_target = False
        self.reached_time = None
        self.extra_frame_timer = None

        self.rgb_topic_template = "/gsplat_render/{cam}/color/image"
        self.rgb_encoding = "Image"
        self.depth_topic_template = "/gsplat_render/{cam}/depth/image"
        self.depth_encoding = "Image"

        self._shutting_down = False
        self.completed_recordings = 0
        self.interrupted_while_recording = False
        self.exit_status = 0
        signal.signal(signal.SIGTERM, self.sigterm_handler)

        self.frame_queue = queue.Queue(maxsize=500)
        self._write_done_event = threading.Event()
        self._writer_thread = threading.Thread(
            target=self.writer_loop, daemon=True)
        self._writer_thread.start()

        self.syncers = {}
        odom_sub = message_filters.Subscriber(self.odom_topic, Odometry)

        for cam_id in self.cam_names.keys():
            rgb_encoding = (
                Image if self.rgb_encoding == "Image" else CompressedImage)
            color_sub = None
            depth_sub = None
            subscribers = []
            if self.record_color:
                color_sub = message_filters.Subscriber(
                    self.rgb_topic_template.format(cam=cam_id), rgb_encoding)
                subscribers.append(color_sub)
            if self.record_depth:
                depth_encoding = (
                    Image if self.depth_encoding == "Image"
                    else CompressedImage)
                depth_sub = message_filters.Subscriber(
                    self.depth_topic_template.format(cam=cam_id),
                    depth_encoding)
                subscribers.append(depth_sub)
            subscribers.append(odom_sub)

            ts = message_filters.ApproximateTimeSynchronizer(
                subscribers, queue_size=100, slop=0.02,
                allow_headerless=True)

            if self.record_color and self.record_depth:
                ts.registerCallback(
                    lambda color_msg, depth_msg, odom_msg, cid=cam_id:
                    self.sync_callback(color_msg, depth_msg, odom_msg, cid))
            elif self.record_color:
                ts.registerCallback(
                    lambda color_msg, odom_msg, cid=cam_id:
                    self.sync_callback(color_msg, None, odom_msg, cid))
            else:
                ts.registerCallback(
                    lambda depth_msg, odom_msg, cid=cam_id:
                    self.sync_callback(None, depth_msg, odom_msg, cid))

            self.syncers[cam_id] = ts

        rospy.Subscriber("/goal_pos", PoseStamped, self.raw_goal_callback)
        rospy.Subscriber(
            "/super/fsm/goal_adjusted", PoseStamped,
            self.adjusted_goal_callback)
        rospy.Subscriber("/goals_list", RosPath, self.waypoint_list_callback)
        rospy.Subscriber("/target_reached", Bool, self.reached_callback)
        if PositionCommand is not None:
            rospy.Subscriber(
                "/super/planner/pos_cmd", PositionCommand,
                self.pos_cmd_callback, queue_size=50)
        if PolynomialTrajectory is not None:
            rospy.Subscriber(
                "/super/planner/poly_traj", PolynomialTrajectory,
                self.poly_traj_callback, queue_size=50)
        if self.record_color:
            rospy.Subscriber(
                "/gsplat_render/camera0/color/info", CameraInfo,
                lambda msg: self.camera_info_callback("color", msg),
                queue_size=1)
        if self.record_depth:
            rospy.Subscriber(
                "/gsplat_render/camera0/depth/info", CameraInfo,
                lambda msg: self.camera_info_callback("depth", msg),
                queue_size=1)

        rospy.loginfo("位置和图像记录器已初始化！")
        print(f"记录编号: {os.path.basename(output_dir)}")
        print(f"样本将写入: {self.output_dir}")
        open("/tmp/data_saver_ready", "w").close()
        rospy.loginfo("所有订阅已就绪，已通知 goal_sender")

    def writer_loop(self):
        while True:
            item = self.frame_queue.get()
            if item is None:
                break
            try:
                self._write_frame(item)
            except SampleBufferFull as exc:
                self._fail_sample("sample_buffer_full", exc)
                break
            except Exception as exc:
                self._fail_sample("frame_write_failed", exc)
                break
            finally:
                self.frame_queue.task_done()
        self._write_done_event.set()

    def _write_frame(self, item):
        camera_id, rgb, depth, timestamp, state, quat, frame_meta = item
        frame_index = self.sample.frame_count
        self.sample.append_frame(rgb, depth, timestamp, state, quat)
        self.frame_counters[camera_id] += 1
        if not self.wam_enabled:
            return
        record = dict(frame_meta or {})
        record.update({
            "frame_id": frame_index,
            "rgb": "rgb.npy" if self.record_color else None,
            "rgb_index": frame_index if self.record_color else None,
            "depth": "depth.npy" if self.record_depth else None,
            "depth_index": frame_index if self.record_depth else None,
            "valid": True,
        })
        with self.wam_lock:
            self.wam_frames.append(record)

    def _fail_sample(self, reason, exc):
        self.sample_failed = True
        self.exit_status = 2
        self.recording = False
        try:
            rospy.logerr("样本失败 (%s): %s" % (reason, exc))
        except Exception:
            pass
        try:
            rospy.signal_shutdown(reason)
        except Exception:
            pass

    def _stop_accepting_frames(self):
        # sync_callback 在同一把锁内检查 recording 并入队；拿到锁再关闭，
        # 保证返回后不会再有在途回调把帧放进队列。
        with self.lock:
            self.recording = False

    def _drain_writer(self):
        writer = getattr(self, "_writer_thread", None)
        if writer is None:
            return True
        if writer.is_alive():
            try:
                self.frame_queue.put(None, timeout=1.0)
            except queue.Full:
                return False
            writer.join(timeout=10.0)
        remaining = self.frame_queue.qsize()
        if writer.is_alive() or remaining:
            try:
                rospy.logerr(
                    "样本写入队列未清空: writer_alive=%s remaining=%d"
                    % (writer.is_alive(), remaining))
            except Exception:
                pass
        return not writer.is_alive() and remaining == 0

    def _finalize_sample(self):
        with self._finalize_lock:
            if self.sample_failed:
                return False
            if self.sample_finalized:
                return True
            self._stop_accepting_frames()
            if not self._drain_writer():
                self.sample_failed = True
                self.exit_status = 2
                return False
            if self.sample_failed:
                return False
            try:
                counts = self.sample.finalize(Path(self.output_dir))
                self._write_meta(counts)
                if self.wam_enabled:
                    self._write_wam_recording(counts)
                else:
                    self._write_goal_events()
            except Exception as exc:
                self.sample_failed = True
                self.exit_status = 2
                try:
                    rospy.logerr("样本 finalize 失败: %s" % exc)
                except Exception:
                    pass
                return False
            self.sample_finalized = True
            self.completed_recordings = max(1, self.completed_recordings)
            with self.wam_lock:
                self.wam_events = []
                self.wam_frames = []
            return True

    def _write_meta(self, counts):
        timestamps = np.load(
            Path(self.output_dir) / "timestamps.npy", mmap_mode="r")
        camera_source = self._camera_info.get(
            "depth") or self._camera_info.get("color") or {}
        renderer = os.environ.get("WAM_RENDERER", "gsplat")
        actual_pitch = 0.0 if renderer == "gsplat" else None
        camera = {
            "K": camera_source.get("K"),
            "D": camera_source.get("D"),
            "R": camera_source.get("R"),
            "P": camera_source.get("P"),
            "width": camera_source.get("width"),
            "height": camera_source.get("height"),
            "pitch_deg": actual_pitch,
            "pitch_source": (
                "identity_extrinsics" if actual_pitch is not None
                else "unknown"),
        }
        payload = {
            "schema": SAMPLE_SCHEMA,
            "scene_id": (os.environ.get("WAM_SCENE_NAME")
                         or os.environ.get("TARGET_SCENE_NAME", "")),
            "group_id": os.environ.get("WAM_GROUP_ID", ""),
            "target_index": _env_index("WAM_TARGET_INDEX"),
            "v_cmd_mps": _env_float("WAM_V_CMD_MPS"),
            "fps": _measured_fps(timestamps),
            "state_frame": "world",
            "quat_order": "wxyz",
            "camera": camera,
        }
        path = Path(self.output_dir) / "meta.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2,
                       sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        os.replace(tmp, path)

    def _write_goal_events(self):
        path = Path(self.output_dir) / "events.jsonl"
        tmp = path.with_name(path.name + ".tmp")
        with self.wam_lock:
            lines = [json.dumps(event, ensure_ascii=False, sort_keys=True,
                                allow_nan=False) for event in self.wam_events]
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""),
                       encoding="utf-8")
        os.replace(tmp, path)

    def _write_wam_recording(self, counts):
        recorder = WamRecorder(Path(self.output_dir), self.wam_metadata)
        with self.wam_lock:
            events = list(self.wam_events)
            frames = list(self.wam_frames)
        for event in events:
            recorder.write_event(event)
        written = 0
        for frame in frames:
            if not recorder.write_frame(frame):
                raise RuntimeError("WAM frame rejected: %s"
                                   % frame.get("frame_id"))
            written += 1
        if written != counts.frames:
            raise RuntimeError(
                "WAM frame count %d != sample frames %d"
                % (written, counts.frames))
        recorder.close({
            "state": "closed",
            "exit_status": self.exit_status,
            "completed_recordings": self.completed_recordings,
            "interrupted": self.interrupted_while_recording,
            "camera": self._camera_info or {"source": "unconfigured"},
        })
        if not recorder.closed:
            raise RuntimeError("WAM recording did not close")

    def sigterm_handler(self, signum, frame):
        if self._shutting_down:
            return
        self._shutting_down = True
        self.interrupted_while_recording = self.recording
        self._stop_accepting_frames()
        rospy.signal_shutdown("SIGTERM received")

    def shutdown(self):
        self._stop_accepting_frames()
        if not self.sample_failed and not self.sample_finalized:
            self._finalize_sample()
        if not self.sample_finalized and self.exit_status == 0:
            self.exit_status = 2
        print(f"数据记录器已安全退出 (status={self.exit_status}).")

    def reached_callback(self, msg):
        if not self.recording or self.reached_target:
            return
        self.reached_time = rospy.Time.now().to_sec()
        self.reached_target = True
        print("[OK] 收到 /target_reached 信号! %.0fs 后开始记录额外帧..."
              % self.reached_delay)
        self.extra_frame_timer = rospy.Timer(
            rospy.Duration(self.capture_period),
            self.extra_frame_tick,
        )

    @staticmethod
    def _stamp_ns(header):
        try:
            return int(header.stamp.to_nsec()) if header.stamp else None
        except (AttributeError, ValueError):
            return None

    def _next_goal_id(self):
        self._goal_seq += 1
        return "goal_%04d" % self._goal_seq

    def _record_event(self, event, wam_only=False):
        if wam_only and not self.wam_enabled:
            return
        with self.wam_lock:
            payload = copy.deepcopy(event)
            payload.setdefault("event_index", len(self.wam_events))
            self.wam_events.append(payload)

    def _record_goal_event(self, source, goal_id, msg, adjusts_goal_id=None):
        pose = msg.pose
        details = {
            "goal_id": goal_id,
            "source": source,
            "position": [pose.position.x, pose.position.y, pose.position.z],
            "orientation": [
                pose.orientation.x, pose.orientation.y,
                pose.orientation.z, pose.orientation.w,
            ],
            "orientation_order": "xyzw",
        }
        if adjusts_goal_id is not None:
            details["adjusts_goal_id"] = adjusts_goal_id
        if source == "raw":
            if self._effective_goal_id is None:
                self._effective_goal_id = goal_id
        else:
            self._effective_goal_id = goal_id
        details["effective"] = goal_id == self._effective_goal_id
        self._record_event({
            "event": "goal",
            "stamp_ns": self._stamp_ns(msg.header),
            "received_stamp_ns": rospy.Time.now().to_nsec(),
            "details": details,
        })

    def raw_goal_callback(self, target):
        goal_id = self._next_goal_id()
        self._last_raw_goal_id = goal_id
        self._record_goal_event("raw", goal_id, target)
        self.goal_callback(target)

    def adjusted_goal_callback(self, target):
        goal_id = self._next_goal_id()
        self._record_goal_event(
            "adjusted", goal_id, target, self._last_raw_goal_id)
        self.goal_callback(target)

    def camera_info_callback(self, name, msg):
        self._camera_info[name] = {
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
            "K": [float(value) for value in msg.K],
            "D": [float(value) for value in msg.D],
            "R": [float(value) for value in msg.R],
            "P": [float(value) for value in msg.P],
        }

    def pos_cmd_callback(self, msg):
        stamp_ns = self._stamp_ns(msg.header)
        reference = {
            "position": [msg.position.x, msg.position.y, msg.position.z],
            "velocity": [msg.velocity.x, msg.velocity.y, msg.velocity.z],
            "acceleration": [
                msg.acceleration.x, msg.acceleration.y, msg.acceleration.z],
            "jerk": [msg.jerk.x, msg.jerk.y, msg.jerk.z],
            "yaw": float(msg.yaw),
            "yaw_dot": float(msg.yaw_dot),
            "trajectory_id": int(msg.trajectory_id),
            "trajectory_flag": int(msg.trajectory_flag),
        }
        with self.lock:
            self._latest_reference = copy.deepcopy(reference)
        self._record_event({
            "event": "pos_cmd",
            "stamp_ns": stamp_ns,
            "received_stamp_ns": rospy.Time.now().to_nsec(),
            "details": reference,
        }, wam_only=True)

    def poly_traj_callback(self, msg):
        if not self.wam_enabled:
            return
        type_flags = int(msg.type)
        details = {
            "trajectory_id": int(msg.trajectory_id),
            "type": type_flags,
            "heartbeat": not bool(type_flags & 2),  # POSITION_TRAJ bit
            "piece_num_pos": int(msg.piece_num_pos),
            "order_pos": int(msg.order_pos),
            "start_WT_pos": {
                "sec": int(msg.start_WT_pos.secs),
                "nsec": int(msg.start_WT_pos.nsecs),
            },
            "coef_pos_x": [float(value) for value in msg.coef_pos_x],
            "coef_pos_y": [float(value) for value in msg.coef_pos_y],
            "coef_pos_z": [float(value) for value in msg.coef_pos_z],
            "time_pos": [float(value) for value in msg.time_pos],
            "piece_num_yaw": int(msg.piece_num_yaw),
            "order_yaw": int(msg.order_yaw),
            "coef_yaw": [float(value) for value in msg.coef_yaw],
            "time_yaw": [float(value) for value in msg.time_yaw],
        }
        if details["trajectory_id"] > 0:
            details["plan_id"] = "traj_%d" % details["trajectory_id"]
        stamp_ns = self._stamp_ns(msg.header)
        self._record_event({
            "event": "plan",
            "stamp_ns": stamp_ns,
            "received_stamp_ns": rospy.Time.now().to_nsec(),
            "details": details,
        }, wam_only=True)
        if not details["heartbeat"]:
            self._record_expert(details, stamp_ns)

    def _record_expert(self, details, stamp_ns):
        durations = details.get("time_pos") or []
        try:
            total = float(sum(float(value) for value in durations))
        except (TypeError, ValueError):
            total = 0.0
        if total <= 0.0:
            return
        horizon = total
        result = plan_ctrl_world(details, horizon)
        start = details.get("start_WT_pos")
        if isinstance(start, dict):
            start_time = (int(start.get("sec", 0))
                          + int(start.get("nsec", 0)) / 1e9)
        else:
            start_time = float("nan")
        replan_time = (
            stamp_ns / 1e9 if stamp_ns is not None
            else rospy.Time.now().to_sec())
        if not math.isfinite(start_time):
            start_time = replan_time
        residual = float(result.get("errors", {}).get("position_max", 0.0))
        try:
            self.sample.append_expert(
                result["ctrl"][None, :, :],
                [replan_time],
                [start_time],
                [float(result.get("horizon_s", horizon))],
                [bool(result.get("valid"))],
                [residual],
            )
        except SampleBufferFull as exc:
            self._fail_sample("expert_buffer_full", exc)

    def goal_callback(self, target):
        self.record_targets(
            [{"position": target.pose.position,
              "orientation": target.pose.orientation}],
            target.header.stamp.to_sec(),
        )

    def waypoint_list_callback(self, msg):
        targets = [
            {"position": pose.pose.position,
             "orientation": pose.pose.orientation}
            for pose in msg.poses
        ]
        if not targets:
            rospy.logwarn("收到空 /goals_list, 忽略")
            return
        goal_id = self._next_goal_id()
        self._last_raw_goal_id = goal_id
        last = msg.poses[-1].pose
        if self._effective_goal_id is None:
            self._effective_goal_id = goal_id
        self._record_event({
            "event": "goal",
            "stamp_ns": self._stamp_ns(msg.header),
            "received_stamp_ns": rospy.Time.now().to_nsec(),
            "details": {
                "goal_id": goal_id,
                "source": "raw",
                "position": [
                    last.position.x, last.position.y, last.position.z],
                "orientation": [
                    last.orientation.x, last.orientation.y,
                    last.orientation.z, last.orientation.w,
                ],
                "orientation_order": "xyzw",
                "waypoints": [
                    [pose.pose.position.x, pose.pose.position.y,
                     pose.pose.position.z]
                    for pose in msg.poses
                ],
                "effective": goal_id == self._effective_goal_id,
            },
        })
        self.record_targets(targets, msg.header.stamp.to_sec())

    def record_targets(self, targets, stamp):
        with self.lock:
            if self.reached_target:
                return
            self.target = {
                "position": targets[-1]["position"],
                "orientation": targets[-1]["orientation"],
            }
            self.target_count += len(targets)
            print("[OK] 已接收目标点 #%d (共 %d 个)"
                  % (self.target_count, len(targets)))
            last_pos = targets[-1]["position"]
            print("目标点位置: X=%.2f, Y=%.2f, Z=%.2f"
                  % (last_pos.x, last_pos.y, last_pos.z))
            if not self.recording:
                self.recording = True
                self.start_recording_time = rospy.Time.now().to_sec()
                self.last_recording_time = self.start_recording_time
                print("[OK] 开始记录位置数据和图像...")

    def sync_callback(self, color_msg, depth_msg, odom_msg, camera_id):
        with self.lock:
            if not self.recording:
                return

            stamp_ns = (
                odom_msg.header.stamp.to_nsec()
                if odom_msg.header.stamp else 0)
            if not self.stamp_gates[camera_id].accept(stamp_ns):
                return

            try:
                rgb = None
                if self.record_color and color_msg is not None:
                    if self.rgb_encoding == "Image":
                        rgb = self.bridge.imgmsg_to_cv2(color_msg, "rgb8")
                    else:
                        rgb = self.bridge.compressed_imgmsg_to_cv2(
                            color_msg, "rgb8")

                depth = None
                if self.record_depth and depth_msg is not None:
                    if self.depth_encoding == "Image":
                        depth = self.bridge.imgmsg_to_cv2(
                            depth_msg, "passthrough")
                        if depth_msg.encoding == "16UC1":
                            depth_mm = depth.astype(np.float32)
                        else:
                            depth = np.nan_to_num(
                                depth, nan=0.0, posinf=0.0, neginf=0.0)
                            depth = np.clip(depth, 0.0, None)
                            depth_mm = depth * 1000.0
                    else:
                        depth = self.bridge.compressed_imgmsg_to_cv2(
                            depth_msg, "passthrough")
                        depth = np.nan_to_num(
                            depth, nan=0.0, posinf=0.0, neginf=0.0)
                        depth = np.clip(depth, 0.0, None)
                        depth_mm = depth * 1000.0
                    depth = np.clip(depth_mm, 0, 65535).astype(np.uint16)

                pos = odom_msg.pose.pose.position
                ori = odom_msg.pose.pose.orientation
                twist = odom_msg.twist.twist.linear
                timestamp = odom_msg.header.stamp.to_sec()
                state = (
                    pos.x, pos.y, pos.z,
                    twist.x, twist.y, twist.z,
                    0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0,
                )
                quat = (ori.w, ori.x, ori.y, ori.z)

                color_stamp_ns = (
                    self._stamp_ns(color_msg.header)
                    if color_msg is not None else None)
                depth_stamp_ns = (
                    self._stamp_ns(depth_msg.header)
                    if depth_msg is not None else None)
                state_stamp_ns = self._stamp_ns(odom_msg.header)
                stamp_values = [
                    value for value in (
                        color_stamp_ns, depth_stamp_ns, state_stamp_ns)
                    if value is not None
                ]
                if state_stamp_ns is None:
                    sync_error_ns = 10 ** 9
                else:
                    sync_error_ns = (
                        max(stamp_values) - min(stamp_values)
                        if stamp_values else 10 ** 9)
                image_msg = color_msg if color_msg is not None else depth_msg
                image_stamp_ns = (
                    color_stamp_ns if color_stamp_ns is not None
                    else depth_stamp_ns)
                pose_seq = (
                    int(getattr(image_msg.header, "seq", 0) or 0)
                    if image_msg is not None else 0)
                render_verified = bool(
                    pose_seq > 0
                    and image_stamp_ns is not None
                    and state_stamp_ns is not None
                    and image_stamp_ns == state_stamp_ns)
                reference = self._latest_reference
                frame_meta = {
                    "rgb_stamp_ns": color_stamp_ns,
                    "depth_stamp_ns": depth_stamp_ns,
                    "state_stamp_ns": state_stamp_ns,
                    "render_pose_stamp_ns": image_stamp_ns,
                    "render_pose_id": str(pose_seq),
                    "state_source": "odom",
                    "render_state_source": (
                        "pose_seq" if render_verified
                        else ("image_header_stamp"
                              if image_stamp_ns is not None else "unavailable")),
                    "render_pose_verified": render_verified,
                    "position": [pos.x, pos.y, pos.z],
                    "orientation": [ori.x, ori.y, ori.z, ori.w],
                    "orientation_order": "xyzw",
                    "velocity": [twist.x, twist.y, twist.z],
                    "acceleration": None,
                    "jerk": None,
                    "sync_error_ns": int(sync_error_ns),
                    "valid": True,
                }
                if render_verified:
                    frame_meta["render_pose_position"] = [
                        pos.x, pos.y, pos.z]
                    frame_meta["render_pose_orientation"] = [
                        ori.x, ori.y, ori.z, ori.w]
                    frame_meta["render_pose_orientation_order"] = "xyzw"
                if reference is not None:
                    frame_meta["reference_position"] = list(
                        reference["position"])
                    frame_meta["reference_velocity"] = list(
                        reference["velocity"])
                    frame_meta["reference_yaw"] = reference["yaw"]
                    frame_meta["reference_source"] = "pos_cmd"

                self.frame_queue.put(
                    (camera_id, rgb, depth, timestamp, state, quat,
                     frame_meta),
                    timeout=0.5,
                )
            except queue.Full:
                self._fail_sample(
                    "frame_queue_full",
                    "写入队列已满，无法继续保留完整样本")
            except Exception as exc:
                self._fail_sample("frame_conversion_failed", exc)

    def extra_frame_tick(self, event):
        if not self.reached_target or not self.recording:
            return
        elapsed = rospy.Time.now().to_sec() - self.reached_time
        if elapsed < self.reached_delay:
            return

        self.extra_frames_count += 1
        print("[OK] 额外记录第 %d/%d 帧"
              % (self.extra_frames_count, self.max_extra_frames))

        if self.extra_frames_count >= self.max_extra_frames:
            if self.keep_alive:
                print("[OK] 已完成额外记录 %d 帧! 等待下一个目标点..."
                      % self.max_extra_frames)
                self.completed_recordings += 1
                cycle_marker = os.path.join(self.output_dir, "cycle_done")
                with open(cycle_marker, "w", encoding="utf-8") as handle:
                    handle.write(f"{self.completed_recordings}\n")
                self._stop_accepting_frames()
                self.reached_target = False
                self.extra_frames_count = 0
                if self.extra_frame_timer:
                    self.extra_frame_timer.shutdown()
                    self.extra_frame_timer = None
            else:
                print("[OK] 已完成额外记录 %d 帧! 将停止记录..."
                      % self.max_extra_frames)
                self.stop_recording(
                    "已到达目标点并完成额外记录%d帧" % self.max_extra_frames)

    def stop_recording(self, reason):
        if self.sample_finalized:
            return
        self._stop_accepting_frames()
        self._finalize_sample()
        self.target = None
        self.target_count = 0
        self.extra_frames_count = 0
        self.reached_target = False
        print("[OK] 记录完成! 数据保存在 %s" % self.output_dir)
        rospy.signal_shutdown(reason)


def _env_float(name):
    value = os.environ.get(name, "")
    if value in ("", "null"):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _env_index(name):
    value = os.environ.get(name, "")
    if value in ("", None):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def _measured_fps(timestamps):
    if len(timestamps) < 2:
        return None
    diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return None
    return float(1.0 / np.median(diffs))


if __name__ == "__main__":
    pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(pos_args) < 1:
        print("参数错误！")
        print("使用方法: python3 data_saver.py [--keep-alive] <output_dir>")
        sys.exit(1)

    rospy.init_node("position_image_recorder")
    recorder = DataSaver(output_dir=pos_args[0])

    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        recorder.shutdown()
    sys.exit(recorder.exit_status)
