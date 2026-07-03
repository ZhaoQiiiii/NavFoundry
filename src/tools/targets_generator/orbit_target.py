#!/usr/bin/env python3

import argparse
import math
import threading

import rospy  # type: ignore
import tf.transformations as tf_trans  # type: ignore
from geometry_msgs.msg import PointStamped, PoseStamped, Quaternion  # type: ignore
from nav_msgs.msg import Odometry, Path  # type: ignore
from std_msgs.msg import Bool, Header  # type: ignore

target_bbox = {"center_x": 8.0, "center_y": 5.0, "center_z": 1.0, "size_x": 5.0, "size_y": 3.0, "size_z": 3.0}


def shutdown_cb(_):
    rospy.signal_shutdown("Node shutdown.")


class OrbitRoutePlannerTest:
    def __init__(self, input_topic, output_topic, goal_processed_topic, loop_mode=False):
        self.lock = threading.Lock()

        # 基本容器
        self.odom_frame_id = "world"
        self.received_odom = False
        self.latest_odom = None
        self.loop_mode = loop_mode
        self.finished = False
        self.last_publish_time = None  # 上一个航点发布时间 (用于超时兜底)
        self.last_published_wp = None  # 上一个航点信息
        self.waypoint_published = False  # 记录当前点是否已经发送过，防止高频重规划
        self.orbit_waypoints = []  # 保存所有离散的三维航点
        self.current_wp_index = 0  # 当前正在前往的航点索引

        # 绕飞参数
        self.orbit_points_count = 6  # 环视航点数
        self.orbit_radius_offest = 2.0  # 环视半径偏移
        self.orbit_height_offset = 0.5  # 期望高度偏移
        self.reach_tolerance = 0.5  # 触发 "到达目标点" 的 2D 距离阈值 (/planning/goal_processed)
        self.wp_timeout = 30.0  # 单个航点的最长等待时间
        self.min_wp_dist = 0.8  # 最小目标距离 (cur_odom to waypoint)

        # ROS Utils
        rospy.Subscriber(input_topic, Odometry, self.odomCallback)
        rospy.Subscriber(goal_processed_topic, PointStamped, self.goalProcessedCallback)
        rospy.Timer(rospy.Duration(0.1), self.stateMachineCallback)
        self.path_pub = rospy.Publisher(output_topic, Path, queue_size=1, latch=True)
        self.face_center_pub = rospy.Publisher("/planning/face_target_center", PointStamped, queue_size=1, latch=True)
        self.done_pub = rospy.Publisher("/inspection/orbit_done", Bool, queue_size=1, latch=True)
        self.publish_face_target_center()

        rospy.loginfo("Orbit-Route Planner Test Started.")
        rospy.loginfo(f"Listening Odom: {input_topic}")
        rospy.loginfo(f"Listening Goal-Processed: {goal_processed_topic}")
        rospy.loginfo(f"Publishing Waypoints to: {output_topic}")

    # Basic
    def generate_orbit_waypoints(self):
        """
        一次性生成所有的绕飞航点 (只有位置，朝向由 ego-planner 中的 traj_server 实时计算)
        """
        cx, cy, cz = target_bbox["center_x"], target_bbox["center_y"], target_bbox["center_z"]
        orbit_radius = max(target_bbox["size_x"], target_bbox["size_y"]) / 2.0 + self.orbit_radius_offest

        waypoints = []
        for i in range(self.orbit_points_count):
            theta = 2.0 * math.pi * i / self.orbit_points_count
            pose = PoseStamped()
            pose.pose.position.x = cx + orbit_radius * math.cos(theta)
            pose.pose.position.y = cy + orbit_radius * math.sin(theta)
            pose.pose.position.z = cz + self.orbit_height_offset
            waypoints.append(pose)

        return waypoints

    def reorder_waypoints_from_nearest(self):
        """
        根据当前 odom 位置，将最近的航点排到列表最前面。
        保持原有循环顺序 (逆时针)，确保绕飞从无人机当前位置开始。
        """
        if not self.orbit_waypoints or self.latest_odom is None:
            return

        op = self.latest_odom.pose.pose.position
        nearest_idx = 0
        nearest_dist = float("inf")
        for i, wp in enumerate(self.orbit_waypoints):
            d = math.sqrt(
                (wp.pose.position.x - op.x) ** 2 + (wp.pose.position.y - op.y) ** 2 + (wp.pose.position.z - op.z) ** 2
            )
            if d < nearest_dist:
                nearest_dist = d
                nearest_idx = i

        if nearest_idx != 0:
            rospy.loginfo(
                "Reordering orbit: nearest wp=%d (dist=%.2fm). " "Original wp0 is now at index %d.",
                nearest_idx,
                nearest_dist,
                (len(self.orbit_waypoints) - nearest_idx) % len(self.orbit_waypoints),
            )
            self.orbit_waypoints = self.orbit_waypoints[nearest_idx:] + self.orbit_waypoints[:nearest_idx]

    def advance_to_next_waypoint(self, reason):
        """
        推进 current_wp_index 并清掉 waypoint_published 标志
        - Loop Mode: 到尾后回到 0
        - Single-Round Mode: 到尾后置 finished=True，并安排关停
        """
        if self.finished:
            return

        prev = self.current_wp_index
        next_index = self.current_wp_index + 1

        if next_index >= len(self.orbit_waypoints):  # Check last waypoint
            if self.loop_mode:  # Loop Mode
                self.current_wp_index = 0
                rospy.loginfo(f"[{reason}] Reached waypoint {prev}. Looping back to 0.")
            else:  # Single-Round Mode
                self.finished = True
                self.clear_face_target_center()
                self.publish_inspection_done()
                rospy.loginfo(f"[{reason}] Reached final waypoint {prev}. Orbit complete, shutting down node.")
                rospy.Timer(rospy.Duration(0.5), shutdown_cb, oneshot=True)
                return

        else:  # Normal advance
            self.current_wp_index = next_index
            rospy.loginfo(f"[{reason}] Reached waypoint {prev}. Advancing to {self.current_wp_index}.")

        self.waypoint_published = False
        self.last_publish_time = None

    def clear_face_target_center(self):
        msg = PointStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "world"
        msg.point.x, msg.point.y, msg.point.z = 0.0, 0.0, float("nan")
        self.face_center_pub.publish(msg)
        rospy.loginfo("Cleared face-target center. (Reverting to motion-direction yaw)")

    def wp_too_close(self, target_pose):
        """
        检查当前 waypoint 是否满足安全距离阈值
        """
        tx = target_pose.pose.position.x
        ty = target_pose.pose.position.y
        tz = target_pose.pose.position.z

        # 1. 检查与当前 odom 的距离
        if self.latest_odom is not None:
            op = self.latest_odom.pose.pose.position
            d_odom = math.sqrt((tx - op.x) ** 2 + (ty - op.y) ** 2 + (tz - op.z) ** 2)
            if d_odom < self.min_wp_dist:
                return True, f"d_odom={d_odom:.2f}m"

        # 2. 检查与上一个 waypoint 的距离
        if self.last_published_wp is not None:
            lx, ly, lz = self.last_published_wp
            d_prev = math.sqrt((tx - lx) ** 2 + (ty - ly) ** 2 + (tz - lz) ** 2)
            if d_prev < self.min_wp_dist:
                return True, f"d_prev={d_prev:.2f}m"

        return False, ""

    # ROS
    def odomCallback(self, msg):
        """
        高频接收 Odom，用于更新当前无人机位置并检查是否到达目标
        """
        with self.lock:
            self.latest_odom = msg

            # 初始化: 收到第一帧 Odom 时，生成航点序列
            if not self.received_odom:
                self.odom_frame_id = "world"
                self.orbit_waypoints = self.generate_orbit_waypoints()
                # self.reorder_waypoints_from_nearest()
                self.received_odom = True
                self.waypoint_published = False
                mode_str = "loop" if self.loop_mode else "single-round"
                rospy.loginfo(f"Generated {len(self.orbit_waypoints)} waypoints [{mode_str}]. Ready to fly.")

    def goalProcessedCallback(self, _):
        """
        事件驱动: 收到来自 orbit ego-planner 的新航点信息，则会立即推进到下一个航点
        orbit ego-planner 完成 / 跳过 / 放弃当前 goal 时都会发一条 /planning/goal_processed
        """
        with self.lock:
            if self.finished or not self.received_odom or not self.waypoint_published:
                return
            self.advance_to_next_waypoint("goal_processed")

    def stateMachineCallback(self, _):
        """
        状态机定时器:
          1. 正常发布 waypoint
          2. 距离兜底（话题丢失时仍可推进）
          3. 超时兜底（避免任何意外原因导致死锁）
        """
        with self.lock:
            if self.finished or not self.received_odom or self.latest_odom is None:
                return

            target_pose = self.orbit_waypoints[self.current_wp_index]

            # 1. 正常发布 waypoint
            if not self.waypoint_published:
                too_close, why = self.wp_too_close(target_pose)
                if too_close:
                    rospy.logwarn(f"Skip waypoint {self.current_wp_index} ({why} < {self.min_wp_dist:.2f}m).")
                    self.advance_to_next_waypoint(f"too_close:{why}")
                    return

                self.publish_current_waypoint(target_pose)
                self.waypoint_published = True
                self.last_publish_time = rospy.Time.now()
                self.last_published_wp = (
                    target_pose.pose.position.x,
                    target_pose.pose.position.y,
                    target_pose.pose.position.z,
                )
                return

            # 2. 距离兜底
            op = self.latest_odom.pose.pose.position
            dist = math.hypot(op.x - target_pose.pose.position.x, op.y - target_pose.pose.position.y)
            if dist < self.reach_tolerance:
                self.advance_to_next_waypoint(f"dist<{self.reach_tolerance:.2f}m")
                return

            # 3. 超时兜底
            if self.last_publish_time is not None:
                elapsed = (rospy.Time.now() - self.last_publish_time).to_sec()
                if elapsed > self.wp_timeout:
                    rospy.logwarn(f"Waypoint {self.current_wp_index} timed out after {elapsed:.1f}s. Forcing advance.")
                    self.advance_to_next_waypoint("timeout")

    def publish_current_waypoint(self, target_pose):
        """
        将单个目标点打包成 EGO-Planner 兼容的 Path 消息并发布
        """
        path_msg = Path()
        path_msg.header.frame_id = self.odom_frame_id
        path_msg.header.stamp = rospy.Time.now()

        # 目标点的 header 也要赋值
        target_pose.header = path_msg.header

        # ego-planner C++ 端只读取 poses[0]
        path_msg.poses.append(target_pose)

        self.path_pub.publish(path_msg)
        rospy.loginfo(
            f"--> Published Waypoint [{self.current_wp_index}]: "
            f"x={target_pose.pose.position.x:.2f}, "
            f"y={target_pose.pose.position.y:.2f}, "
            f"z={target_pose.pose.position.z:.2f}"
        )

    def publish_inspection_done(self):
        msg = Bool()
        msg.data = True
        self.done_pub.publish(msg)
        rospy.loginfo("Published inspection done signal to /inspection/orbit_done.")

    def publish_face_target_center(self):
        msg = PointStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "world"
        msg.point.x = target_bbox["center_x"]
        msg.point.y = target_bbox["center_y"]
        msg.point.z = target_bbox["center_z"]
        self.face_center_pub.publish(msg)
        rospy.loginfo(f"Published face-target center: ({msg.point.x:.2f}, {msg.point.y:.2f}, {msg.point.z:.2f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="/drone_0_visual_slam/odom")
    parser.add_argument("--output", type=str, default="/waypoint_generator/waypoints")
    parser.add_argument("--goal-processed", dest="goal_processed", type=str, default="/planning/goal_processed")
    parser.add_argument("--loop", action="store_true", help="Enable loop orbit mode.")
    args, unknown = parser.parse_known_args()

    rospy.init_node("orbit_route_planner_test")

    OrbitRoutePlannerTest(
        input_topic=rospy.get_param("~input_topic", args.input),
        output_topic=rospy.get_param("~output_topic", args.output),
        goal_processed_topic=rospy.get_param("~goal_processed_topic", args.goal_processed),
        loop_mode=rospy.get_param("~loop_mode", args.loop),
    )

    rospy.spin()


if __name__ == "__main__":
    main()
