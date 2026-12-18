#!/usr/bin/env python3
"""ROS 1 bridge: odom -> SensorSim pose, TCP depth/cloud -> ROS topics."""

import argparse
import sys
import threading
import time

import rospy
import tf2_ros
import yaml
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, PointCloud2

from bridge_helpers import load_global_cloud_or_none
from cloud2 import cloud2_from_xyz_i
from sensor_client import SensorClient, receive_timeout_seconds
from sensor_messages import camera_info_message, depth_message

RECONNECT_SECONDS = 0.2
THREAD_JOIN_SECONDS = 3.0


def load_sensor_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("传感器配置顶层必须是映射: %s" % path)
    mode = data.get("mode")
    if mode not in ("lidar", "depth", "both"):
        raise ValueError("mode 必须是 lidar/depth/both: %r" % (mode,))
    world_frame = data.get("world_frame")
    body_frame = data.get("body_frame")
    if not world_frame or not body_frame:
        raise ValueError("world_frame/body_frame 必须存在")
    config = {
        "mode": mode,
        "world_frame": world_frame,
        "body_frame": body_frame,
        "depth": data.get("depth") or {},
        "lidar_rate_hz": float((data.get("lidar") or {}).get("rate_hz") or 0.0)
        if mode in ("lidar", "both") else 0.0,
        "depth_rate_hz": float((data.get("depth") or {}).get("rate_hz") or 0.0)
        if mode in ("depth", "both") else 0.0,
    }
    if mode in ("depth", "both") and not config["depth"]:
        raise ValueError("depth 模式需要 depth 配置")
    return config


class SensorBridge:
    def __init__(self, args, config):
        self.args = args
        self.config = config
        self.mode = config["mode"]
        self.uses_lidar = self.mode in ("lidar", "both")
        self.uses_depth = self.mode in ("depth", "both")
        self.world_frame = config["world_frame"]
        self.body_frame = config["body_frame"]

        self.stop_event = threading.Event()
        self.stopped = False
        self.lifecycle_lock = threading.Lock()
        self.threads = []

        self.client = SensorClient(
            args.host, args.pose_port,
            cloud_port=args.cloud_port if self.uses_lidar else None,
            depth_port=args.depth_port if self.uses_depth else None,
            world_frame=self.world_frame,
            body_frame=self.body_frame)
        self.receive_timeout = receive_timeout_seconds(
            config.get("lidar_rate_hz"), config.get("depth_rate_hz"))

        self.depth_publisher = None
        self.camera_info_publisher = None
        self.cloud_publisher = None
        self.global_publisher = None
        self.global_timer = None
        self.tf_broadcaster = None

        if self.uses_depth:
            self.depth_publisher = rospy.Publisher(
                args.depth_image_topic, Image, queue_size=1)
            self.camera_info_publisher = rospy.Publisher(
                args.camera_info_topic, CameraInfo, queue_size=1)
            self.tf_broadcaster = tf2_ros.StaticTransformBroadcaster()
        if self.uses_lidar:
            self.cloud_publisher = rospy.Publisher(
                args.local_cloud_topic, PointCloud2, queue_size=1)
            self.global_publisher = rospy.Publisher(
                args.global_cloud_topic, PointCloud2, queue_size=1)
            self.global_timer = rospy.Timer(
                rospy.Duration(0.5), self.publish_global)

        self.global_lock = threading.Lock()
        self.global_cloud = None
        self.global_load_attempted = False
        self.last_global_connections = 0

        self.odom_subscriber = rospy.Subscriber(
            args.odom_topic, Odometry, self.odom_callback, queue_size=1)

    def start(self):
        if self.tf_broadcaster is not None:
            self.publish_static_transform()
        if self.uses_depth:
            self.threads.append(threading.Thread(
                target=self.depth_loop, name="sensorsim-depth", daemon=True))
        if self.uses_lidar:
            self.threads.append(threading.Thread(
                target=self.cloud_loop, name="sensorsim-cloud", daemon=True))
        for thread in self.threads:
            thread.start()
        rospy.loginfo("SensorSim bridge started (mode=%s)", self.mode)

    def run(self):
        self.start()
        rospy.spin()

    def stop(self):
        with self.lifecycle_lock:
            if self.stopped:
                return
            self.stopped = True
        self.stop_event.set()
        self.client.close()
        self.odom_subscriber.unregister()
        if self.global_timer is not None:
            self.global_timer.shutdown()
        for publisher in (self.depth_publisher, self.camera_info_publisher,
                          self.cloud_publisher, self.global_publisher):
            if publisher is not None:
                publisher.unregister()
        for thread in list(self.threads):
            if thread is not threading.current_thread():
                thread.join(timeout=THREAD_JOIN_SECONDS)

    def publish_static_transform(self):
        depth = self.config["depth"]
        extrinsics = depth.get("extrinsics") or {}
        translation = extrinsics.get("translation_xyz") or [0.0, 0.0, 0.0]
        rotation = extrinsics.get("rotation_xyzw") or [0.0, 0.0, 0.0, 1.0]
        transform = TransformStamped()
        transform.header.stamp = rospy.Time.now()
        transform.header.frame_id = self.body_frame
        transform.child_frame_id = depth.get("frame_id", "depth_optical")
        transform.transform.translation.x = float(translation[0])
        transform.transform.translation.y = float(translation[1])
        transform.transform.translation.z = float(translation[2])
        transform.transform.rotation.x = float(rotation[0])
        transform.transform.rotation.y = float(rotation[1])
        transform.transform.rotation.z = float(rotation[2])
        transform.transform.rotation.w = float(rotation[3])
        self.tf_broadcaster.sendTransform(transform)

    def odom_callback(self, message):
        if self.stop_event.is_set() or rospy.is_shutdown():
            return
        if message.header.frame_id != self.world_frame:
            rospy.logwarn_throttle(
                5.0,
                "拒绝 odom：header.frame_id=%r 与 world_frame=%r 不符",
                message.header.frame_id, self.world_frame)
            return
        if message.child_frame_id != self.body_frame:
            rospy.logwarn_throttle(
                5.0,
                "拒绝 odom：child_frame_id=%r 与 body_frame=%r 不符",
                message.child_frame_id, self.body_frame)
            return
        pose = message.pose.pose
        try:
            self.client.send_pose(
                [pose.position.x, pose.position.y, pose.position.z],
                [pose.orientation.x, pose.orientation.y,
                 pose.orientation.z, pose.orientation.w],
                message.header.stamp.secs, message.header.stamp.nsecs)
        except (OSError, ValueError, ConnectionError) as error:
            rospy.logwarn_throttle(2.0, "发送 pose 失败: %s", error)

    def depth_loop(self):
        while not self.stop_event.is_set() and not rospy.is_shutdown():
            try:
                header, depth = self.client.receive_depth(self.receive_timeout)
            except TimeoutError:
                continue
            except (OSError, EOFError, ValueError, ConnectionError) as error:
                if self.stop_event.is_set():
                    break
                rospy.logwarn_throttle(2.0, "接收 depth 失败: %s", error)
                time.sleep(RECONNECT_SECONDS)
                continue
            self.depth_publisher.publish(depth_message(header, depth))
            self.camera_info_publisher.publish(camera_info_message(header))

    def cloud_loop(self):
        while not self.stop_event.is_set() and not rospy.is_shutdown():
            try:
                header, points = self.client.receive_cloud(self.receive_timeout)
            except TimeoutError:
                continue
            except (OSError, EOFError, ValueError, ConnectionError) as error:
                if self.stop_event.is_set():
                    break
                rospy.logwarn_throttle(2.0, "接收 cloud 失败: %s", error)
                time.sleep(RECONNECT_SECONDS)
                continue
            stamp = rospy.Time(int(header["stamp_sec"]),
                               int(header["stamp_nsec"]))
            self.cloud_publisher.publish(
                cloud2_from_xyz_i(points, stamp, header["frame_id"]))

    def publish_global(self, _event):
        connections = self.global_publisher.get_num_connections()
        if connections == 0:
            self.last_global_connections = 0
            return
        with self.global_lock:
            if self.global_cloud is None and not self.global_load_attempted:
                self.global_load_attempted = True
                self.global_cloud = load_global_cloud_or_none(self.args.pcd_file)
                if self.global_cloud is None:
                    rospy.logwarn("全局 PCD/PLY 不可用，禁用全局点云: %s",
                                  self.args.pcd_file)
                    return
            if self.global_cloud is None:
                return
            if connections == self.last_global_connections:
                return
            self.global_publisher.publish(cloud2_from_xyz_i(
                self.global_cloud, rospy.Time.now(), self.world_frame))
            self.last_global_connections = connections


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="SensorSim ROS 1 bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--pose-port", type=int, default=19100)
    parser.add_argument("--cloud-port", type=int, default=19101)
    parser.add_argument("--depth-port", type=int, default=19102)
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--odom-topic", default="/super/sim/lidar_slam/odom")
    parser.add_argument("--depth-image-topic",
                        default="/sensor_sim/depth/image_raw")
    parser.add_argument("--camera-info-topic",
                        default="/sensor_sim/depth/camera_info")
    parser.add_argument("--local-cloud-topic",
                        default="/super/sim/cloud_registered")
    parser.add_argument("--global-cloud-topic", default="/super/sim/global_pc")
    parser.add_argument("--pcd-file", default="",
                        help="全局点云场景（PCD 或点云 PLY）")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rospy.init_node("sensor_sim_bridge", anonymous=True)
    try:
        config = load_sensor_config(args.config_file)
    except (OSError, ValueError, yaml.YAMLError) as error:
        rospy.logerr("无法读取传感器配置 %s: %s", args.config_file, error)
        return 2
    bridge = SensorBridge(args, config)
    rospy.on_shutdown(bridge.stop)
    try:
        bridge.run()
    except rospy.ROSInterruptException:
        pass
    finally:
        bridge.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main(rospy.myargv(argv=sys.argv)[1:]))
