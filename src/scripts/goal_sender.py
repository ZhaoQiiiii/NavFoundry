#!/usr/bin/env python3
"""
goal_sender.py — 发送目标点 + 等待无人机到达

用法: python3 goal_sender.py <x> <y> <z> <roll> <pitch> <yaw> [odom_topic] [threshold] [timeout]
  退出码: 0=到达  1=超时  2=参数错误
"""

import sys
import math

import rospy
import tf.transformations
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool


def main():
    if len(sys.argv) < 7:
        print("用法: python3 goal_sender.py <x> <y> <z> <roll> <pitch> <yaw> [odom_topic] [threshold] [timeout]")
        sys.exit(2)

    tx = float(sys.argv[1])
    ty = float(sys.argv[2])
    tz = float(sys.argv[3])
    roll = float(sys.argv[4])
    pitch = float(sys.argv[5])
    yaw = float(sys.argv[6])

    odom_topic = sys.argv[7] if len(sys.argv) > 7 else "/drone_0_visual_slam/odom"
    threshold = float(sys.argv[8]) if len(sys.argv) > 8 else 0.3
    timeout = float(sys.argv[9]) if len(sys.argv) > 9 else 60.0

    rospy.init_node("goal_sender", anonymous=True, disable_signals=True)

    # ---------- 1. 发送目标点 ----------
    # latch=True: data_saver.py 晚订阅也能收到; 延迟3s等它初始化
    pub = rospy.Publisher("/uav_actions", PoseStamped, queue_size=1, latch=True)
    rospy.sleep(3.0)

    goal = PoseStamped()
    goal.header.stamp = rospy.Time.now()
    goal.header.frame_id = "world"
    goal.pose.position.x = tx
    goal.pose.position.y = ty
    goal.pose.position.z = tz
    q = tf.transformations.quaternion_from_euler(roll, pitch, yaw)
    goal.pose.orientation.x = q[0]
    goal.pose.orientation.y = q[1]
    goal.pose.orientation.z = q[2]
    goal.pose.orientation.w = q[3]
    pub.publish(goal)
    rospy.sleep(0.5)

    rospy.loginfo("目标点已发送: (%.3f, %.3f, %.3f) yaw=%.3f  |  等待到达...", tx, ty, tz, yaw)

    # ---------- 2. 等待到达 ----------
    reached_pub = rospy.Publisher('/target_reached', Bool, queue_size=1, latch=True)
    reached = {"flag": False, "last_dist": float("inf")}

    def odom_cb(msg: Odometry):
        p = msg.pose.pose.position
        d = math.sqrt((p.x - tx) ** 2 + (p.y - ty) ** 2 + (p.z - tz) ** 2)
        reached["last_dist"] = d
        if d < threshold:
            reached["flag"] = True

    sub = rospy.Subscriber(odom_topic, Odometry, odom_cb, queue_size=1)

    rate = rospy.Rate(10)
    start = rospy.Time.now()
    last_log = start

    while not rospy.is_shutdown():
        if reached["flag"]:
            reached_pub.publish(Bool(data=True))
            rospy.loginfo("已到达目标点! 距离 %.3fm < %.3fm (已通知 data_saver)", reached["last_dist"], threshold)
            sys.exit(0)

        elapsed = (rospy.Time.now() - start).to_sec()
        if elapsed > timeout:
            rospy.logwarn("等待到达超时 (%.0fs), 最终距离 %.3fm", timeout, reached["last_dist"])
            sys.exit(1)

        # 每 5 秒打印进度
        if (rospy.Time.now() - last_log).to_sec() > 5.0:
            rospy.loginfo("距目标 %.3fm (阈值 %.3fm)  |  %.0f/%.0fs",
                          reached["last_dist"], threshold, elapsed, timeout)
            last_log = rospy.Time.now()

        rate.sleep()


if __name__ == "__main__":
    main()
