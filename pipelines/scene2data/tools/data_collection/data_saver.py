#!/usr/bin/env python3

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

import message_filters
import numpy as np
import rospy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as RosPath
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Bool

from capture_config import load_capture_flags
from sample_buffer import SampleBuffer, SampleBufferFull
from stamp_gate import FrameStampGate

SYNC_SLOP_NS = 20_000_000  # 0.02 s


def resize_depth(depth, width, height):
    """Downsample/upsample uint16 depth to ``height x width``."""
    depth = np.asarray(depth)
    source_height, source_width = depth.shape[:2]
    if (source_width, source_height) == (width, height):
        return depth

    # Integer block average keeps all pixels and preserves zero-only holes.
    if source_height % height == 0 and source_width % width == 0:
        y_step = source_height // height
        x_step = source_width // width
        blocks = depth.reshape(
            height, y_step, width, x_step).astype(np.float32)
        valid = blocks > 0
        counts = valid.sum(axis=(1, 3))
        sums = np.where(valid, blocks, 0.0).sum(axis=(1, 3))
        averaged = np.zeros((height, width), dtype=np.float32)
        np.divide(sums, counts, out=averaged, where=counts > 0)
        return np.clip(
            np.rint(averaged), 0, np.iinfo(np.uint16).max).astype(np.uint16)

    y_index = np.minimum(
        (np.arange(height) * source_height) // height, source_height - 1)
    x_index = np.minimum(
        (np.arange(width) * source_width) // width, source_width - 1)
    return np.ascontiguousarray(depth[y_index[:, None], x_index[None, :]])


def resize_rgb(rgb, width, height):
    """Nearest-neighbour resize for an HxWx3 uint8 RGB frame."""
    rgb = np.asarray(rgb)
    source_height, source_width = rgb.shape[:2]
    if (source_width, source_height) == (width, height):
        return rgb
    y_index = np.minimum(
        (np.arange(height) * source_height) // height, source_height - 1)
    x_index = np.minimum(
        (np.arange(width) * source_width) // width, source_width - 1)
    return np.ascontiguousarray(rgb[y_index[:, None], x_index[None, :]])


def resize_camera(camera, width, height):
    """Return a copy of ``camera`` with pinhole intrinsics scaled to width/height."""
    resized = dict(camera)
    source_width = int(camera["width"])
    source_height = int(camera["height"])
    resized["width"] = int(width)
    resized["height"] = int(height)
    if (source_width, source_height) == (width, height):
        return resized

    scale_x = float(width) / source_width
    scale_y = float(height) / source_height
    intrinsics = [float(value) for value in camera.get("K", [])]
    if len(intrinsics) == 9:
        intrinsics[0] *= scale_x
        intrinsics[1] *= scale_x
        intrinsics[2] *= scale_x
        intrinsics[3] *= scale_y
        intrinsics[4] *= scale_y
        intrinsics[5] *= scale_y
        resized["K"] = intrinsics
    projection = [float(value) for value in camera.get("P", [])]
    if len(projection) == 12:
        for index in (0, 1, 2, 3):
            projection[index] *= scale_x
        for index in (4, 5, 6, 7):
            projection[index] *= scale_y
        resized["P"] = projection
    return resized


class DataSaver:
    def __init__(self, output_dir):
        self.keep_alive = "--keep-alive" in sys.argv
        self.record_color, self.record_depth = load_capture_flags()
        if not self.record_depth:
            raise RuntimeError(
                "RECORD_DEPTH 必须为 true；深度是必需数据")

        self.capture_fps = int(os.environ.get("CAPTURE_FPS", "30"))
        self.capture_period = 1.0 / self.capture_fps
        depth_width = int(os.environ.get("DEPTH_WIDTH", "0") or 0)
        depth_height = int(os.environ.get("DEPTH_HEIGHT", "0") or 0)
        if (depth_width > 0) != (depth_height > 0):
            raise RuntimeError(
                "DEPTH_WIDTH and DEPTH_HEIGHT must both be set or both be 0")
        self.depth_size = (
            (depth_width, depth_height) if depth_width > 0 else None)

        self.max_extra_frames = 5
        self.reached_delay = 0.5
        self.output_dir = output_dir
        self.odom_topic = "/super/sim/lidar_slam/odom"

        self.sample = SampleBuffer(
            self.record_color, self.record_depth, fps=self.capture_fps)
        self.sample_finalized = False
        self.sample_failed = False
        self._finalize_lock = threading.Lock()

        self.goal_pose = None
        self.goal_source = None
        self.goal_cycle_stamp_ns = None
        self.goal_stamp_ns = None
        self.goal_frozen = False
        self.capture_complete = False
        self.reached_frame_count = 0

        self._camera_info = {}

        self.recording = False
        self.start_recording_time = None
        self.last_recording_time = None

        self.cam_names = {"camera0": "前"}
        self.stamp_gates = {
            cam_id: FrameStampGate() for cam_id in self.cam_names}
        self.frame_counters = {"camera0": 0}

        # 可重入：SIGTERM 处理器可能在主线程正持锁时关闭接收。
        self.lock = threading.RLock()
        self.bridge = CvBridge()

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

            if self.record_color:
                ts.registerCallback(
                    lambda color_msg, depth_msg, odom_msg, cid=cam_id:
                    self.sync_callback(color_msg, depth_msg, odom_msg, cid))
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
        if self.record_color:
            rospy.Subscriber(
                "/gsplat_render/camera0/color/info", CameraInfo,
                lambda msg: self.camera_info_callback("color", msg),
                queue_size=1)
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
        camera_id, rgb, depth, timestamp, state, quat = item
        self.sample.append_frame(rgb, depth, timestamp, state, quat)
        self.frame_counters[camera_id] += 1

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

    def _fail_finalize(self, reason):
        self.sample_failed = True
        self.exit_status = 2
        try:
            rospy.logerr("样本 finalize 失败: %s" % reason)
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
            with self.lock:
                self.goal_frozen = True
            if not self._drain_writer():
                self._fail_finalize("writer_drain_timeout")
                return False
            if self.sample_failed:
                return False
            if not self.capture_complete:
                self._fail_finalize("capture_incomplete")
                return False
            if self.goal_pose is None:
                self._fail_finalize("goal_missing")
                return False
            if not self._camera_complete(self._camera_info.get("depth")):
                self._fail_finalize("camera_missing")
                return False
            try:
                counts = self.sample.finalize(Path(self.output_dir))
                self._write_meta(counts)
                self.write_goal()
            except Exception as exc:
                self._fail_finalize(exc)
                return False
            self.sample_finalized = True
            self.completed_recordings = max(1, self.completed_recordings)
            return True

    def _write_meta(self, counts):
        timestamps = np.load(
            Path(self.output_dir) / "timestamps.npy", mmap_mode="r")
        camera_source = self._camera_info.get("depth")
        if not self._camera_complete(camera_source):
            raise RuntimeError("depth camera info is incomplete")
        camera = {
            "frame_id": camera_source["frame_id"],
            "width": int(camera_source["width"]),
            "height": int(camera_source["height"]),
            "K": [float(value) for value in camera_source["K"]],
            "D": [float(value) for value in camera_source["D"]],
            "R": [float(value) for value in camera_source["R"]],
            "P": [float(value) for value in camera_source["P"]],
            "pitch_deg": 0.0,
            "pitch_source": "identity_extrinsics",
        }
        if self.depth_size is not None:
            camera = resize_camera(
                camera, self.depth_size[0], self.depth_size[1])
        payload = {
            "camera": camera,
            "depth_scale_m": 0.001,
            "timestamps_unit": "seconds",
            "fps": _measured_fps(timestamps),
            "state_frame": "world",
            "orientation_order": "wxyz",
        }
        path = Path(self.output_dir) / "meta.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2,
                       sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _camera_complete(camera):
        if not isinstance(camera, dict):
            return False
        for key, length in (("K", 9), ("D", 5), ("R", 9), ("P", 12)):
            values = camera.get(key)
            if not isinstance(values, (list, tuple)) \
                    or len(values) != length:
                return False
        frame_id = camera.get("frame_id")
        width = camera.get("width")
        height = camera.get("height")
        return (isinstance(frame_id, str) and bool(frame_id.strip())
                and isinstance(width, int) and width > 0
                and isinstance(height, int) and height > 0)

    def write_goal(self):
        with self.lock:
            if self.goal_pose is None:
                raise RuntimeError("goal is missing")
            self.goal_frozen = True
            payload = {
                "frame": "world",
                "position": [float(value)
                             for value in self.goal_pose["position"]],
                "orientation": [float(value)
                                for value in self.goal_pose["orientation"]],
            }
        path = Path(self.output_dir) / "goal.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2,
                       sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        os.replace(tmp, path)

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

    @staticmethod
    def _stamp_ns(header):
        try:
            return int(header.stamp.to_nsec()) if header.stamp else None
        except (AttributeError, TypeError, ValueError):
            return None

    def _message_stamp_ns(self, msg):
        header = getattr(msg, "header", None)
        stamp_ns = self._stamp_ns(header)
        if stamp_ns is None or stamp_ns <= 0:
            return None
        return stamp_ns

    @staticmethod
    def _pose_values(pose):
        try:
            position = [
                float(pose.position.x),
                float(pose.position.y),
                float(pose.position.z),
            ]
            w = float(pose.orientation.w)
            x = float(pose.orientation.x)
            y = float(pose.orientation.y)
            z = float(pose.orientation.z)
        except (AttributeError, TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in position + [w, x, y, z]):
            return None
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if norm <= 0.0 or not math.isfinite(norm):
            return None
        return {
            "position": position,
            "orientation": [w / norm, x / norm, y / norm, z / norm],
        }

    def goal_callback(self, target, source="raw"):
        stamp_ns = self._message_stamp_ns(target)
        if stamp_ns is None:
            rospy.logwarn("忽略无有效时间的目标 (%s)" % source)
            return
        header = getattr(target, "header", None)
        frame_id = getattr(header, "frame_id", "") if header is not None else ""
        if frame_id not in ("", "world"):
            rospy.logwarn("忽略非 world 目标: %s" % frame_id)
            return
        values = self._pose_values(getattr(target, "pose", None))
        if values is None:
            rospy.logwarn("忽略无效目标位姿 (%s)" % source)
            return
        self._select_goal(values, stamp_ns, source)

    def raw_goal_callback(self, target):
        self.goal_callback(target, source="raw")

    def adjusted_goal_callback(self, target):
        self.goal_callback(target, source="adjusted")

    def waypoint_list_callback(self, msg):
        poses = getattr(msg, "poses", None) or []
        if not poses:
            rospy.logwarn("收到空 /goals_list, 忽略")
            return
        stamp_ns = self._message_stamp_ns(msg)
        if stamp_ns is None:
            rospy.logwarn("忽略无有效时间的 /goals_list")
            return
        values = self._pose_values(poses[-1].pose)
        if values is None:
            rospy.logwarn("忽略无效的 /goals_list 最终目标")
            return
        self._select_goal(values, stamp_ns, "raw")

    def _select_goal(self, values, stamp_ns, source):
        with self.lock:
            if self.goal_frozen or self.sample_finalized or self.sample_failed:
                return
            cycle_stamp = self.goal_cycle_stamp_ns
            if source == "raw":
                if cycle_stamp is not None and stamp_ns == cycle_stamp:
                    return
                if (self.goal_source == "adjusted"
                        and self.goal_stamp_ns is not None
                        and stamp_ns <= self.goal_stamp_ns):
                    return
                if cycle_stamp is None or stamp_ns > cycle_stamp:
                    self.goal_cycle_stamp_ns = stamp_ns
                    self._apply_goal(values, stamp_ns, "raw")
            else:
                if cycle_stamp is not None and stamp_ns < cycle_stamp:
                    return
                if (self.goal_source == "adjusted"
                        and self.goal_stamp_ns is not None
                        and stamp_ns < self.goal_stamp_ns):
                    return
                if cycle_stamp is None:
                    self.goal_cycle_stamp_ns = stamp_ns
                self._apply_goal(values, stamp_ns, "adjusted")

    def _apply_goal(self, values, stamp_ns, source):
        self.goal_pose = values
        self.goal_source = source
        self.goal_stamp_ns = stamp_ns
        if not self.recording:
            self.capture_complete = False
            self.recording = True
            self.start_recording_time = rospy.Time.now().to_sec()
            self.last_recording_time = self.start_recording_time
            print("[OK] 已接收目标点，开始记录位置数据和图像...")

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

    def reached_callback(self, msg):
        if not bool(getattr(msg, "data", msg)):
            return
        with self.lock:
            if not self.recording or self.reached_target:
                return
            self.reached_time = rospy.Time.now().to_sec()
            self.reached_target = True
            self.reached_frame_count = self.sample.frame_count
        print("[OK] 收到 /target_reached 信号! %.0fs 后开始记录额外帧..."
              % self.reached_delay)
        self.extra_frame_timer = rospy.Timer(
            rospy.Duration(self.capture_period),
            self.extra_frame_tick,
        )

    def extra_frame_tick(self, event):
        if not self.reached_target or not self.recording:
            return
        elapsed = rospy.Time.now().to_sec() - self.reached_time
        if elapsed < self.reached_delay:
            return

        new_frames = self.sample.frame_count - self.reached_frame_count
        if new_frames <= 0:
            return

        print("[OK] 额外记录第 %d/%d 帧"
              % (new_frames, self.max_extra_frames))

        if new_frames < self.max_extra_frames:
            return

        with self.lock:
            self.capture_complete = True
        if self.keep_alive:
            print("[OK] 已完成额外记录 %d 帧! 等待下一个目标点..."
                  % self.max_extra_frames)
            self.completed_recordings += 1
            cycle_marker = str(Path(self.output_dir).with_name(
                Path(self.output_dir).name + ".cycle_done"))
            with open(cycle_marker, "w", encoding="utf-8") as handle:
                handle.write(f"{self.completed_recordings}\n")
            self._stop_accepting_frames()
            with self.lock:
                self.reached_target = False
                self.reached_frame_count = self.sample.frame_count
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
        print("[OK] 记录完成! 数据保存在 %s" % self.output_dir)
        rospy.signal_shutdown(reason)

    def sample_timestamp(self, depth_msg):
        stamp_ns = self._depth_stamp_ns(depth_msg)
        if stamp_ns is None:
            return None
        return stamp_ns / 1e9

    @staticmethod
    def _depth_stamp_ns(depth_msg):
        header = getattr(depth_msg, "header", None)
        stamp_ns = DataSaver._stamp_ns(header)
        if stamp_ns is None or stamp_ns <= 0:
            return None
        return stamp_ns

    def sync_callback(self, color_msg, depth_msg, odom_msg, camera_id):
        with self.lock:
            if not self.recording:
                return

            depth_stamp_ns = self._depth_stamp_ns(depth_msg)
            if depth_stamp_ns is None:
                return
            if not self.stamp_gates[camera_id].accept(depth_stamp_ns):
                return

            state_stamp_ns = self._stamp_ns(
                getattr(odom_msg, "header", None))
            if state_stamp_ns is None:
                return
            stamps = [depth_stamp_ns, state_stamp_ns]
            if color_msg is not None:
                color_stamp_ns = self._stamp_ns(
                    getattr(color_msg, "header", None))
                if color_stamp_ns is None:
                    return
                stamps.append(color_stamp_ns)
            if max(stamps) - min(stamps) > SYNC_SLOP_NS:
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

                if depth is not None and self.depth_size is not None:
                    target_width, target_height = self.depth_size
                    if depth.shape != (target_height, target_width):
                        depth = resize_depth(
                            depth, target_width, target_height)
                    if (rgb is not None
                            and rgb.shape[:2] != (target_height, target_width)):
                        rgb = resize_rgb(rgb, target_width, target_height)

                pos = odom_msg.pose.pose.position
                ori = odom_msg.pose.pose.orientation
                twist = odom_msg.twist.twist.linear
                timestamp = depth_stamp_ns / 1e9
                state = (
                    pos.x, pos.y, pos.z,
                    twist.x, twist.y, twist.z,
                    0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0,
                )
                quat = (ori.w, ori.x, ori.y, ori.z)

                self.frame_queue.put(
                    (camera_id, rgb, depth, timestamp, state, quat),
                    timeout=0.5,
                )
            except queue.Full:
                self._fail_sample(
                    "frame_queue_full",
                    "写入队列已满，无法继续保留完整样本")
            except Exception as exc:
                self._fail_sample("frame_conversion_failed", exc)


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
