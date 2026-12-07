#!/usr/bin/env python3

import copy
import json
import os
import queue
import signal
import subprocess as sp
import sys
import threading
from pathlib import Path
from typing import Literal

import cv2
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

from saver_status import final_status
from wam_recorder import RecordingError, WamRecorder


class DataSaver:
    VIDEO_RESOLUTIONS = {
        "480p": (854, 480),
        "720p": (1280, 720),
        "1080p": (1920, 1080),
        "2K": (2560, 1440),
        "4K": (3840, 2160),
    }

    def __init__(self, output_dir, image_dir, data_file):
        self.keep_alive = "--keep-alive" in sys.argv
        self.record_depth = True  # 启用深度图保存

        self.capture_fps = 15  # pipeline 主时钟 (Hz)，匹配渲染器发布频率
        self.capture_period = 1.0 / self.capture_fps

        self.image_fps = 15  # 图像保存频率 (Hz)，与渲染帧率一致（每帧保存）
        self.video_fps = 24  # 视频帧率 (Hz)
        self.video_resolution = "720p"  # "480p" / "720p" / "1080p" / "2K" / "4K"
        self.video_crf = 17  # 视频 CRF 质量参数
        self.video_preset = "fast"  # ffmpeg 编码预设

        self.extra_frames_count = 0
        self.max_extra_frames = 5  # 达到目标点后所保存的图像帧数
        self.reached_delay = 0.5  # 收到信号后延迟多久才开始记录额外帧 (秒)
        self.output_dir = output_dir
        self.odom_topic = "/super/sim/lidar_slam/odom"

        self.wam = None
        self._latest_reference = None
        self._camera_info = {}
        self._goal_seq = 0
        self._last_raw_goal_id = None
        if os.environ.get("ZW_WAM_RECORD", "0") == "1":
            try:
                metadata = json.loads(os.environ.get(
                    "ZW_WAM_RECORD_METADATA", "{}"))
            except ValueError as exc:
                raise RuntimeError(
                    "ZW_WAM_RECORD_METADATA 不是合法 JSON: %s" % exc)
            self.wam = WamRecorder(Path(output_dir), metadata)

        self.recording = False
        self.start_recording_time = None
        self.last_recording_time = None

        self.cam_names = {
            "camera0": "前",
        }
        self.last_capture_stamps = {
            "camera0": 0.0,
        }
        self.frame_counters = {
            "camera0": 0,
        }
        self.image_save_interval = self.capture_fps // self.image_fps  # 1（每帧保存）

        self.lock = threading.Lock()
        self.data_file = data_file
        self.file = None
        self.target_file = os.path.join(output_dir, "target_points.csv")
        self.bridge = CvBridge()

        self.target = None
        self.target_count = 0
        self.reached_target = False
        self.reached_time = None
        self.extra_frame_timer = None

        # RGB Camera
        self.rgb_topic_template = "/gsplat_render/{cam}/color/image"
        self.rgb_encoding: Literal["Image", "Compressed"] = "Image"
        self.image_dir = image_dir

        os.makedirs(self.image_dir, exist_ok=True)
        self.image_counters = {"camera0": 0}
        self.camera_dirs = {
            "camera0": os.path.join(self.image_dir, "front"),
        }
        for camera_dir in self.camera_dirs.values():
            os.makedirs(camera_dir, exist_ok=True)

        # Depth Camera
        self.depth_topic_template = "/gsplat_render/{cam}/depth/image"
        self.depth_encoding: Literal["Image", "Compressed"] = "Image"
        self.depth_dir = os.path.join(os.path.dirname(image_dir), "depth_images")

        if self.record_depth:
            os.makedirs(self.depth_dir, exist_ok=True)
            self.depth_counters = {
                "camera0": 0,
            }
            self.depth_camera_dirs = {
                "camera0": os.path.join(self.depth_dir, "front"),
            }
            for depth_camera_dir in self.depth_camera_dirs.values():
                os.makedirs(depth_camera_dir, exist_ok=True)

        # Video Recording (libx264 CPU 编码)
        self.record_video = True
        self.video_cameras = {
            "camera0": True,  # 前
        }
        self.video_dir = os.path.join(os.path.dirname(image_dir), "videos")
        self.video_procs = {}
        self._video_initialized = {}

        if self.record_video:
            os.makedirs(self.video_dir, exist_ok=True)

        # 异步写入线程：避免磁盘 I/O 阻塞 ROS 回调
        self.frame_queue = queue.Queue(maxsize=500)
        self._write_done_event = threading.Event()
        self._writer_thread = threading.Thread(target=self.writer_loop, daemon=True)
        self._writer_thread.start()

        self._shutting_down = False
        self.completed_recordings = 0
        self.video_ok = True
        self.video_expected = self.record_video
        self.interrupted_while_recording = False
        self.exit_status = 0
        signal.signal(signal.SIGTERM, self.sigterm_handler)

        # ROS Utils
        self.syncers = {}
        odom_sub = message_filters.Subscriber(self.odom_topic, Odometry)

        for cam_id in self.cam_names.keys():
            rgb_encoding = Image if self.rgb_encoding == "Image" else CompressedImage
            color_sub = message_filters.Subscriber(
                self.rgb_topic_template.format(cam=cam_id), rgb_encoding)

            if self.record_depth:
                depth_encoding = Image if self.rgb_encoding == "Image" else CompressedImage
                depth_sub = message_filters.Subscriber(
                    self.depth_topic_template.format(cam=cam_id), depth_encoding)
                subscribers = [color_sub, depth_sub, odom_sub]
            else:
                subscribers = [color_sub, odom_sub]

            ts = message_filters.ApproximateTimeSynchronizer(subscribers, queue_size=10, slop=0.02, allow_headerless=True)

            if self.record_depth:
                ts.registerCallback(lambda color_msg, depth_msg, odom_msg, cid=cam_id: self.sync_callback(color_msg, depth_msg, odom_msg, cid))
            else:
                ts.registerCallback(lambda color_msg, odom_msg, cid=cam_id: self.sync_callback(color_msg, None, odom_msg, cid))

            self.syncers[cam_id] = ts

        with open(self.target_file, "w") as f:
            f.write("目标点ID,时间戳(秒),位置X,位置Y,位置Z,姿态X,姿态Y,姿态Z,姿态W\n")
        rospy.Subscriber("/goal_pos", PoseStamped, self.raw_goal_callback)
        rospy.Subscriber(
            "/super/fsm/goal_adjusted", PoseStamped, self.adjusted_goal_callback)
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
        rospy.Subscriber(
            "/gsplat_render/camera0/color/info", CameraInfo,
            lambda msg: self.camera_info_callback("color", msg), queue_size=1)
        rospy.Subscriber(
            "/gsplat_render/camera0/depth/info", CameraInfo,
            lambda msg: self.camera_info_callback("depth", msg), queue_size=1)

        # 打印信息
        rospy.loginfo("位置和图像记录器已初始化！")
        print(f"记录编号: {os.path.basename(output_dir)}")
        print(f"目标点将存储在: {self.target_file}")

        print("摄像头图像将存储在:")
        for cam_id, cam_dir in self.camera_dirs.items():
            print(f"  {self.cam_names[cam_id]}摄像头: {os.path.basename(cam_dir)}/")

        if self.record_depth:
            print("深度图像将存储在:")
            for cam_id, depth_dir in self.depth_camera_dirs.items():
                print(f"  {self.cam_names[cam_id]}深度摄像头: {os.path.basename(depth_dir)}/")

        if self.record_video:
            print(
                f"视频录制: {os.path.basename(self.video_dir)}/  "
                f"分辨率={self.video_resolution}  帧率={self.video_fps}fps  "
                f"CRF={self.video_crf}  preset={self.video_preset}"
            )
            for cam_id in self.cam_names:
                status = "[ON]" if self.video_cameras.get(cam_id, False) else "[OFF]"
                print(f"  {status} {self.cam_names[cam_id]}摄像头")

        # 通知 goal_sender：所有订阅已就绪，可以开始发布目标点
        open("/tmp/data_saver_ready", "w").close()
        rospy.loginfo("所有订阅已就绪，已通知 goal_sender")

    def ensure_video_writer(self, camera_id, cv_color):
        """惰性初始化：根据首帧分辨率创建 ffmpeg 编码子进程"""
        if camera_id in self._video_initialized:
            return
        self._video_initialized[camera_id] = True

        h, w = cv_color.shape[:2]
        video_path = os.path.join(self.video_dir, f"{camera_id}.mp4")
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "bgr24",
            "-r",
            str(self.capture_fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            self.video_preset,
            "-crf",
            str(self.video_crf),
            "-r",
            str(self.video_fps),
            video_path,
        ]

        self.video_procs[camera_id] = sp.Popen(
            cmd,
            stdin=sp.PIPE,
            stderr=sp.DEVNULL,
        )
        print(f"  视频录制已启动: {camera_id} ({w}x{h})")

    def finalize_video_procs(self):
        """关闭所有 ffmpeg 子进程的 stdin，等待编码完成；返回是否全部成功"""
        ok = True
        for cam_id, proc in list(self.video_procs.items()):
            try:
                proc.stdin.close()
                code = proc.wait(timeout=10)
                if code != 0:
                    ok = False
                    rospy.logwarn(f"ffmpeg 编码失败 (退出码 {code}): {cam_id}")
                else:
                    print(f"  视频已保存: {cam_id}.mp4")
            except (BrokenPipeError, OSError):
                ok = False
                proc.kill()
                proc.wait()
            except sp.TimeoutExpired:
                ok = False
                proc.kill()
                proc.wait()
                rospy.logwarn(f"ffmpeg 编码超时，已强制终止: {cam_id}")
        self.video_procs.clear()
        self._video_initialized.clear()
        return ok

    def writer_loop(self):
        """独立线程：从队列取出帧数据，执行磁盘 I/O（cv2.imwrite + file.write）"""
        while True:
            item = self.frame_queue.get()
            if item is None:  # 停止哨兵
                break

            camera_id, cv_color, cv_depth, odom_data, frame_meta = item

            try:
                cam_name = self.cam_names[camera_id]
                current_time = odom_data[7]

                # 帧计数（每帧 +1，用于确定性节流）
                self.frame_counters[camera_id] += 1

                # RGB Image (每 image_save_interval 帧存一张)
                if self.frame_counters[camera_id] % self.image_save_interval == 0:
                    color_filename = f"{camera_id}_{self.image_counters[camera_id]:05d}.jpg"
                    self.image_counters[camera_id] += 1
                    color_path = os.path.join(self.camera_dirs[camera_id], color_filename)
                    color_ok = bool(cv2.imwrite(color_path, cv_color))

                    # Depth Image
                    depth_ok = True
                    depth_path = None
                    if self.record_depth and cv_depth is not None:
                        depth_filename = f"depth_{camera_id}_{self.depth_counters[camera_id]:05d}.png"
                        self.depth_counters[camera_id] += 1
                        depth_path = os.path.join(self.depth_camera_dirs[camera_id], depth_filename)
                        depth_ok = bool(cv2.imwrite(depth_path, cv_depth))
                        if color_ok and depth_ok:
                            print(f"[OK] 已同步保存{cam_name}摄像头: {color_filename}, 深度: {depth_filename}")
                        else:
                            print(f"[ERR] 写入{cam_name}摄像头图像失败: {color_filename}, 深度: {depth_filename}")
                    else:
                        depth_filename = None
                        if color_ok:
                            print(f"[OK] 已保存{cam_name}摄像头: {color_filename}")
                        else:
                            print(f"[ERR] 写入{cam_name}摄像头图像失败: {color_filename}")

                    if self.wam is not None:
                        record = dict(frame_meta or {})
                        record["frame_id"] = self.image_counters[camera_id] - 1
                        record["rgb"] = os.path.relpath(
                            color_path, self.output_dir)
                        record["depth"] = (
                            os.path.relpath(depth_path, self.output_dir)
                            if depth_path is not None and depth_ok else None)
                        record["valid"] = bool(color_ok and depth_ok)
                        if not record["valid"]:
                            record["reason"] = "image_write_failed"
                        try:
                            self.wam.write_frame(record)
                        except RecordingError as exc:
                            rospy.logerr("WAM 帧记录失败: %s" % exc)

                    # Save data.csv (仅 camera0，与图像保存同步)
                    if camera_id == "camera0" and color_ok and depth_ok:
                        pos_x, pos_y, pos_z, ori_x, ori_y, ori_z, ori_w, _ = odom_data
                        self.file.write(f"{current_time:.3f},{pos_x:.3f},{pos_y:.3f},{pos_z:.3f},")
                        self.file.write(f"{ori_x:.6f},{ori_y:.6f},{ori_z:.6f},{ori_w:.6f},")

                        if self.record_depth and depth_filename is not None:
                            self.file.write(f"{color_filename},{depth_filename}\n")
                        else:
                            self.file.write(f"{color_filename}\n")

                # Video frame (全帧率，不受 image_fps 节流影响)
                if self.record_video and self.video_cameras.get(camera_id, False):
                    w, h = self.VIDEO_RESOLUTIONS[self.video_resolution]
                    video_frame = cv2.resize(cv_color, (w, h), interpolation=cv2.INTER_LINEAR)
                    self.ensure_video_writer(camera_id, video_frame)
                    proc = self.video_procs.get(camera_id)
                    if proc is not None and proc.poll() is None:
                        try:
                            proc.stdin.write(video_frame.tobytes())
                        except (BrokenPipeError, OSError):
                            rospy.logerr(f"ffmpeg 进程异常退出 (摄像头 {camera_id})")
                            self.video_procs.pop(camera_id, None)

            except Exception as e:
                rospy.logerr(f"处理摄像头 {camera_id} 数据时出错: {str(e)}")
            finally:
                self.frame_queue.task_done()

        # 哨兵触发：关闭视频编码、关闭文件，通知主线程
        if self.record_video:
            self.video_ok = self.finalize_video_procs()
        if self.file:
            self.file.close()
        self._write_done_event.set()

    def sigterm_handler(self, signum, frame):
        """SIGTERM 信号处理器 — 触发 rospy 安全退出"""
        if self._shutting_down:
            return
        self._shutting_down = True
        self.interrupted_while_recording = self.recording
        self.recording = False
        rospy.signal_shutdown("SIGTERM received")

    def shutdown(self):
        """统一安全退出：排空写入队列，关闭文件与视频进程"""
        interrupted = self.recording or self.interrupted_while_recording
        self.recording = False

        # 通知 writer thread 排空并退出
        if self._writer_thread.is_alive():
            try:
                self.frame_queue.put(None, timeout=1.0)
            except queue.Full:
                pass
            self._writer_thread.join(timeout=10.0)
            if self._writer_thread.is_alive():
                self.video_ok = False

        # Fallback：writer 未正常关闭文件时兜底
        if self.file and not self.file.closed:
            self.file.close()

        # Fallback：强制清理可能残留的 ffmpeg 进程
        if self.record_video and self.video_procs:
            self.video_ok = False
            for proc in self.video_procs.values():
                proc.kill()
                proc.wait()
            self.video_procs.clear()
            print("视频进程已强制清理.")

        self.exit_status = final_status(
            self.completed_recordings,
            interrupted,
            self.video_ok,
            self.video_expected,
        )
        if self.wam is not None:
            try:
                self.wam.close({
                    "state": "closed",
                    "exit_status": self.exit_status,
                    "completed_recordings": self.completed_recordings,
                    "interrupted": interrupted,
                    "video_ok": self.video_ok,
                    "camera": self._camera_info or {
                        "source": "unconfigured"},
                })
            except RecordingError as exc:
                rospy.logerr("WAM recording 关闭失败: %s" % exc)
        print(f"数据记录器已安全退出 (status={self.exit_status}).")

    def reached_callback(self, msg):
        """接收 goal_sender 的统一到达信号"""
        if not self.recording or self.reached_target:
            return
        self.reached_time = rospy.Time.now().to_sec()
        self.reached_target = True
        print(f"[OK] 收到 /target_reached 信号! {self.reached_delay:.0f}s 后开始记录额外帧...")

        # 启动独立定时器驱动额外帧计数，不依赖任何特定 camera 的回调频率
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

    def _record_goal_event(self, source, goal_id, msg, adjusts_goal_id=None):
        if self.wam is None:
            return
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
        self.wam.write_event({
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
        if self.wam is not None:
            self.wam.write_event({
                "event": "pos_cmd",
                "stamp_ns": stamp_ns,
                "received_stamp_ns": rospy.Time.now().to_nsec(),
                "details": reference,
            })

    def poly_traj_callback(self, msg):
        if self.wam is None:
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
        self.wam.write_event({
            "event": "plan",
            "stamp_ns": self._stamp_ns(msg.header),
            "received_stamp_ns": rospy.Time.now().to_nsec(),
            "details": details,
        })

    def goal_callback(self, target):
        """单目标模式: /goal_pos 或 /super/fsm/goal_adjusted 触发"""
        self.record_targets(
            [
                {
                    "position": target.pose.position,
                    "orientation": target.pose.orientation,
                }
            ],
            target.header.stamp.to_sec(),
        )

    def waypoint_list_callback(self, msg):
        """连续模式: 收到 /goals_list (nav_msgs/Path) → 记录全部航点并开始录制"""
        targets = [
            {
                "position": pose.pose.position,
                "orientation": pose.pose.orientation,
            }
            for pose in msg.poses
        ]
        if not targets:
            rospy.logwarn("收到空 /goals_list, 忽略")
            return
        if self.wam is not None:
            goal_id = self._next_goal_id()
            self._last_raw_goal_id = goal_id
            self.wam.write_event({
                "event": "goal",
                "stamp_ns": self._stamp_ns(msg.header),
                "received_stamp_ns": rospy.Time.now().to_nsec(),
                "details": {
                    "goal_id": goal_id,
                    "source": "raw",
                    "waypoints": [
                        [pose.pose.position.x, pose.pose.position.y,
                         pose.pose.position.z]
                        for pose in msg.poses
                    ],
                    "orientation_order": "xyzw",
                },
            })
        self.record_targets(targets, msg.header.stamp.to_sec())

    def record_targets(self, targets, stamp):
        """写入目标点列表到 target_points.csv, 首次触发时开始记录数据"""
        with self.lock:
            # 到达后不再接受新目标
            if self.reached_target:
                return

            self.target = {
                "position": targets[-1]["position"],
                "orientation": targets[-1]["orientation"],
            }

            # target_points.csv
            with open(self.target_file, "a") as f:  # add
                for t in targets:
                    self.target_count += 1
                    pos = t["position"]
                    ori = t["orientation"]
                    f.write(f"{self.target_count},")
                    f.write(f"{stamp:.3f},")
                    f.write(f"{pos.x:.3f},{pos.y:.3f},{pos.z:.3f},")
                    f.write(f"{ori.x:.6f},{ori.y:.6f},{ori.z:.6f},{ori.w:.6f}\n")
            print(f"[OK] 已保存目标点 #{self.target_count} (共 {len(targets)} 个) 到 {os.path.basename(self.target_file)}")
            last_pos = targets[-1]["position"]
            print(f"目标点位置: X={last_pos.x:.2f}, Y={last_pos.y:.2f}, Z={last_pos.z:.2f}")

            # data.csv
            if not self.recording:
                self.file = open(self.data_file, "w", buffering=1)
                if not self.record_depth:
                    self.file.write("绝对时间戳(秒),位置X,位置Y,位置Z,姿态X,姿态Y,姿态Z,姿态W,前摄像头图像\n")
                else:
                    self.file.write("绝对时间戳(秒),位置X,位置Y,位置Z,姿态X,姿态Y,姿态Z,姿态W,前摄像头图像,前深度图像\n")

                self.recording = True  # 开始记录数据！
                self.start_recording_time = rospy.Time.now().to_sec()
                self.last_recording_time = self.start_recording_time
                print("[OK] 开始记录位置数据和图像...")

    def sync_callback(self, color_msg, depth_msg, odom_msg, camera_id):
        """ROS 回调：快速转换图像并放入写入队列，不在此处做磁盘 I/O"""
        with self.lock:
            if not self.recording:
                return

            # 控制数据记录频率
            current_stamp = max(
                color_msg.header.stamp.to_sec() if color_msg.header.stamp else 0,
                (depth_msg.header.stamp.to_sec() if self.record_depth and depth_msg and depth_msg.header.stamp else 0),
                odom_msg.header.stamp.to_sec() if odom_msg.header.stamp else 0,
            )
            if current_stamp - self.last_capture_stamps[camera_id] < self.capture_period:
                return
            self.last_capture_stamps[camera_id] = current_stamp

            try:
                # RGB Image (CPU 转换，轻量)
                if self.rgb_encoding == "Image":
                    cv_color = self.bridge.imgmsg_to_cv2(color_msg, "bgr8")
                else:
                    cv_color = self.bridge.compressed_imgmsg_to_cv2(color_msg, "rgb8")
                # Depth Image (CPU 转换，轻量)
                cv_depth = None
                if self.record_depth and depth_msg is not None:
                    if self.depth_encoding == "Image":
                        cv_depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
                        # 渲染器发布的是 16UC1 毫米，直接使用；其他编码（如 32FC1 米制）才需要换算
                        if depth_msg.encoding == "16UC1":
                            depth_mm = cv_depth.astype(np.float32)
                        else:
                            cv_depth = np.nan_to_num(cv_depth, nan=0.0, posinf=0.0, neginf=0.0)
                            cv_depth = np.clip(cv_depth, 0.0, None)  # 只去掉负值
                            depth_mm = cv_depth * 1000.0
                    else:
                        cv_depth = self.bridge.compressed_imgmsg_to_cv2(depth_msg, "passthrough")
                        cv_depth = np.nan_to_num(cv_depth, nan=0.0, posinf=0.0, neginf=0.0)
                        cv_depth = np.clip(cv_depth, 0.0, None)  # 只去掉负值
                        depth_mm = cv_depth * 1000.0
                    cv_depth = np.clip(depth_mm, 0, 65535).astype(np.uint16)

                # Odometry
                pos = odom_msg.pose.pose.position
                ori = odom_msg.pose.pose.orientation
                current_time = odom_msg.header.stamp.to_sec()
                odom_data = (
                    pos.x,
                    pos.y,
                    pos.z,
                    ori.x,
                    ori.y,
                    ori.z,
                    ori.w,
                    current_time,
                )

                color_stamp_ns = self._stamp_ns(color_msg.header)
                depth_stamp_ns = (
                    self._stamp_ns(depth_msg.header)
                    if self.record_depth and depth_msg is not None else None)
                state_stamp_ns = self._stamp_ns(odom_msg.header)
                if color_stamp_ns is None or state_stamp_ns is None:
                    sync_error_ns = 10 ** 9
                else:
                    stamp_values = [
                        value for value in (
                            color_stamp_ns, depth_stamp_ns, state_stamp_ns)
                        if value is not None
                    ]
                    sync_error_ns = (
                        max(stamp_values) - min(stamp_values)
                        if stamp_values else 10 ** 9)
                pose_seq = int(getattr(color_msg.header, "seq", 0) or 0)
                render_verified = bool(
                    pose_seq > 0
                    and color_stamp_ns is not None
                    and state_stamp_ns is not None
                    and color_stamp_ns == state_stamp_ns)
                reference = self._latest_reference
                frame_meta = {
                    "rgb_stamp_ns": color_stamp_ns,
                    "depth_stamp_ns": depth_stamp_ns,
                    "state_stamp_ns": state_stamp_ns,
                    "render_pose_stamp_ns": color_stamp_ns,
                    "render_pose_id": str(pose_seq),
                    "state_source": "odom",
                    "render_state_source": (
                        "pose_seq" if render_verified
                        else "image_header_stamp"),
                    "render_pose_verified": render_verified,
                    "position": [pos.x, pos.y, pos.z],
                    "orientation": [ori.x, ori.y, ori.z, ori.w],
                    "orientation_order": "xyzw",
                    "velocity": [
                        odom_msg.twist.twist.linear.x,
                        odom_msg.twist.twist.linear.y,
                        odom_msg.twist.twist.linear.z,
                    ],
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

                # 将帧数据推入异步写入队列（非阻塞，队列满时最多等 0.5s）
                self.frame_queue.put(
                    (camera_id, cv_color, cv_depth, odom_data, frame_meta),
                    timeout=0.5,
                )

            except queue.Full:
                rospy.logwarn(f"写入队列已满，丢弃摄像头 {camera_id} 帧")
                if self.wam is not None:
                    self.wam.write_event({
                        "event": "frame_dropped",
                        "details": {
                            "frame_id": self.image_counters[camera_id],
                            "reason": "queue_full",
                        },
                    })
            except Exception as e:
                rospy.logerr(f"处理摄像头 {camera_id} 数据时出错: {str(e)}")

    def extra_frame_tick(self, event):
        """独立于 camera 回调的额外帧定时器"""
        if not self.reached_target or not self.recording:
            return
        elapsed = rospy.Time.now().to_sec() - self.reached_time
        if elapsed < self.reached_delay:
            return

        self.extra_frames_count += 1
        print(f"[OK] 额外记录第 {self.extra_frames_count}/{self.max_extra_frames} 帧")

        if self.extra_frames_count >= self.max_extra_frames:
            if self.keep_alive:
                # 连续模式：重置状态，等待下一个目标点，不 shutdown
                print(f"[OK] 已完成额外记录 {self.max_extra_frames} 帧! 等待下一个目标点...")
                self.completed_recordings += 1
                cycle_marker = os.path.join(self.output_dir, "cycle_done")
                with open(cycle_marker, "w", encoding="utf-8") as handle:
                    handle.write(f"{self.completed_recordings}\n")
                self.recording = False
                self.reached_target = False
                self.extra_frames_count = 0
                if self.extra_frame_timer:
                    self.extra_frame_timer.shutdown()
                    self.extra_frame_timer = None
            else:
                print(f"[OK] 已完成额外记录 {self.max_extra_frames} 帧! 将停止记录...")
                self.stop_recording(f"已到达目标点并完成额外记录{self.max_extra_frames}帧")

    def stop_recording(self, reason):
        if not self.recording:
            return
        self.recording = False  # 结束数据记录！
        self.target = None
        self.target_count = 0
        self.extra_frames_count = 0

        # 通知写入线程退出，等待所有队列项写入完成
        self._write_done_event.clear()
        self.frame_queue.put(None)  # 停止哨兵
        if not self._write_done_event.wait(timeout=10.0):
            self.video_ok = False
        self.completed_recordings += 1

        self.reached_target = False
        print(f"[OK] 记录完成! 数据保存在 {self.output_dir}")
        print(f"位置数据: {os.path.basename(self.data_file)}")
        print(f"目标点数据: {os.path.basename(self.target_file)}")

        print("图像统计:")
        total_color = 0
        for cam_id, count in self.image_counters.items():
            print(f"  {self.cam_names[cam_id]}摄像头: {count} 张")
            total_color += count
        print(f"  彩色图像总计: {total_color} 张")

        total_depth = 0
        if self.record_depth:
            print("深度图像统计:")
            total_depth = 0
            for cam_id, count in self.depth_counters.items():
                print(f"  {self.cam_names[cam_id]}深度摄像头: {count} 张")
                total_depth += count
            print(f"  深度图像总计: {total_depth} 张")

        print(f"  所有图像总计: {total_color + total_depth} 张")

        if self.record_video:
            print(f"视频文件: {os.path.basename(self.video_dir)}/")
            for cam_id in self.cam_names:
                video_path = os.path.join(self.video_dir, f"{cam_id}.mp4")
                if os.path.exists(video_path):
                    size_mb = os.path.getsize(video_path) / (1024 * 1024)
                    print(f"  {self.cam_names[cam_id]}摄像头: {cam_id}.mp4 ({size_mb:.1f} MB)")

        rospy.signal_shutdown(reason)


if __name__ == "__main__":
    pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(pos_args) < 3:
        print("参数错误！")
        print("使用方法: python3 data_saver.py [--keep-alive] <output_dir> <image_dir> <data_file>")
        sys.exit(1)

    rospy.init_node("position_image_recorder")
    recorder = DataSaver(output_dir=pos_args[0], image_dir=pos_args[1], data_file=pos_args[2])

    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        recorder.shutdown()
    sys.exit(recorder.exit_status)
