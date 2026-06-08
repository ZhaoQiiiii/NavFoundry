#!/usr/bin/env python3

import math
import sys

import rospy
import tf.transformations
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64


def normalize_angle(angle):
    """将角度限制在 [-π, π] 范围内"""
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def hover_odom_callback(state):
    """悬停稳定检测 → 更新 vz"""

    def cb(msg):
        state["vz"] = msg.twist.twist.linear.z

    return cb


def yaw_odom_callback(state):
    """等待旋转 → 更新当前 yaw"""

    def cb(msg):
        q = msg.pose.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
        state["current_yaw"] = yaw

    return cb


def main():
    if len(sys.argv) < 3:
        print(
            "用法: python3 pub_yaw.py <target_x> <target_y> " "[odom_topic] [threshold]"
        )
        sys.exit(2)

    target_x = float(sys.argv[1])
    target_y = float(sys.argv[2])

    odom_topic = sys.argv[3] if len(sys.argv) > 3 else "/drone_0_visual_slam/odom"
    yaw_threshold = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05  # rad (~2.86°)

    rospy.init_node("pub_yaw", anonymous=True, disable_signals=True)

    # 1. 等待无人机悬停稳定（解决启动瞬态 z 掉落问题）
    rospy.loginfo("等待无人机悬停稳定...")
    hover_state = {"vz": 99.0}
    hover_stable_start = None

    hover_sub = rospy.Subscriber(
        odom_topic, Odometry, hover_odom_callback(hover_state), queue_size=1
    )
    hover_rate = rospy.Rate(10)

    while not rospy.is_shutdown():
        if abs(hover_state["vz"]) < 0.1:
            if hover_stable_start is None:
                hover_stable_start = rospy.Time.now()
            elif (rospy.Time.now() - hover_stable_start).to_sec() > 0.5:
                rospy.loginfo("无人机悬停稳定 (vz=%.3f m/s)", hover_state["vz"])
                break
        else:
            hover_stable_start = None

        hover_rate.sleep()
    hover_sub.unregister()

    # 2. 获取当前位姿
    rospy.loginfo("正在从 %s 获取里程计数据...", odom_topic)
    try:
        odom = rospy.wait_for_message(odom_topic, Odometry, timeout=10.0)
    except rospy.ROSException:
        rospy.logerr("无法从 %s 获取里程计数据 (超时 10s)", odom_topic)
        sys.exit(1)

    cx = odom.pose.pose.position.x
    cy = odom.pose.pose.position.y

    q = odom.pose.pose.orientation
    _, _, current_yaw = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

    rospy.loginfo(
        "当前位置: (%.3f, %.3f)  当前 yaw: %.4f rad (%.1f°)",
        cx,
        cy,
        current_yaw,
        math.degrees(current_yaw),
    )

    # 3. 计算指向目标点的 heading
    target_heading = math.atan2(target_y - cy, target_x - cx)
    rospy.loginfo(
        "目标点: (%.3f, %.3f)  计算 heading: %.4f rad (%.1f°)",
        target_x,
        target_y,
        target_heading,
        math.degrees(target_heading),
    )

    # 4. 发布 yaw 指令
    pub = rospy.Publisher("/planning/yaw_cmd", Float64, queue_size=1, latch=True)
    pub.publish(Float64(data=target_heading))
    rospy.sleep(0.2)
    rospy.loginfo(
        "已发送原地旋转指令: heading=%.4f rad (%.1f°) → /planning/yaw_cmd",
        target_heading,
        math.degrees(target_heading),
    )

    # 5. 持续监控 odom，等待 yaw 收敛
    rospy.loginfo("等待无人机完成原地旋转 (阈值 %.3f rad)...", yaw_threshold)

    state = {"current_yaw": current_yaw, "stable_start": None}
    hold_time = 0.3

    sub = rospy.Subscriber(odom_topic, Odometry, yaw_odom_callback(state), queue_size=1)

    rate = rospy.Rate(20)
    last_log = rospy.Time.now()

    while not rospy.is_shutdown():
        yaw_err = abs(normalize_angle(target_heading - state["current_yaw"]))

        if yaw_err < yaw_threshold:
            if state["stable_start"] is None:
                state["stable_start"] = rospy.Time.now()
            elif (rospy.Time.now() - state["stable_start"]).to_sec() >= hold_time:
                rospy.loginfo(
                    "原地旋转完成! yaw_err=%.4f rad (%.1f°)",
                    yaw_err,
                    math.degrees(yaw_err),
                )
                sys.exit(0)
        else:
            state["stable_start"] = None

        if (rospy.Time.now() - last_log).to_sec() > 3.0:
            rospy.loginfo(
                "旋转中... yaw_err=%.4f rad (%.1f°)",
                yaw_err,
                math.degrees(yaw_err),
            )
            last_log = rospy.Time.now()

        rate.sleep()


if __name__ == "__main__":
    main()
