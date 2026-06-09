#!/usr/bin/env python3

import math
import sys

import rospy
import tf.transformations
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool


def odom_callback(
    target_pt, reached, fsm_signals, dist_threshold, vel_threshold, hold_time
):
    """里程计回调：计算距离/速度，三条件满足后置 reached["flag"]"""

    def cb(msg: Odometry):
        p = msg.pose.pose.position
        v = msg.twist.twist.linear
        d = math.sqrt(
            (p.x - target_pt["x"]) ** 2
            + (p.y - target_pt["y"]) ** 2
            + (p.z - target_pt["z"]) ** 2
        )
        speed = math.sqrt(v.x**2 + v.y**2 + v.z**2)
        reached["last_dist"] = d
        reached["last_speed"] = speed

        if d < dist_threshold and speed < vel_threshold and fsm_signals["traj_done"]:
            if reached["stable_start"] is None:
                reached["stable_start"] = rospy.Time.now()
            elif (rospy.Time.now() - reached["stable_start"]).to_sec() >= hold_time:
                reached["flag"] = True
        else:
            reached["stable_start"] = None

    return cb


def traj_done_callback(fsm_signals):
    """FSM 轨迹执行完毕"""

    def cb(msg: Bool):
        if msg.data:
            fsm_signals["traj_done"] = True
            rospy.loginfo("收到 /traj_done 信号 (FSM 轨迹执行完毕)!")

    return cb


def goal_abandoned_callback(fsm_signals):
    """FSM 放弃当前目标"""

    def cb(msg: Bool):
        if msg.data:
            fsm_signals["goal_abandoned"] = True
            rospy.logwarn("收到 /goal_abandoned 信号 (FSM 放弃当前目标)!")

    return cb


def goal_adjusted_callback(target_pt, fsm_signals, reached):
    """FSM 因障碍物调整目标点 → 更新判定坐标，重置 traj_done"""

    def cb(msg: PoseStamped):
        nx, ny, nz = msg.pose.position.x, msg.pose.position.y, msg.pose.position.z
        if (
            abs(nx - target_pt["x"]) < 1e-6
            and abs(ny - target_pt["y"]) < 1e-6
            and abs(nz - target_pt["z"]) < 1e-6
        ):
            return

        offset = math.sqrt(
            (nx - target_pt["x"]) ** 2
            + (ny - target_pt["y"]) ** 2
            + (nz - target_pt["z"]) ** 2
        )
        rospy.loginfo(
            "FSM 调整目标点: (%.3f, %.3f, %.3f) → (%.3f, %.3f, %.3f) 偏移 %.3fm",
            target_pt["x"],
            target_pt["y"],
            target_pt["z"],
            nx,
            ny,
            nz,
            offset,
        )
        target_pt["x"], target_pt["y"], target_pt["z"] = nx, ny, nz
        fsm_signals["traj_done"] = False  # FSM 会重规划到新目标
        reached["stable_start"] = None  # 距离变了，重置稳定计时器

    return cb


def main():
    if len(sys.argv) < 7:
        print(
            "用法: python3 pub_goal.py <x> <y> <z> <roll> <pitch> <yaw> "
            "[odom_topic] [dist_threshold] [vel_threshold] [hold_time]"
        )
        sys.exit(2)

    tx = float(sys.argv[1])
    ty = float(sys.argv[2])
    tz = float(sys.argv[3])
    roll = float(sys.argv[4])
    pitch = float(sys.argv[5])
    yaw = float(sys.argv[6])

    odom_topic = sys.argv[7] if len(sys.argv) > 7 else "/drone_0_visual_slam/odom"
    dist_threshold = float(sys.argv[8]) if len(sys.argv) > 8 else 0.3
    vel_threshold = float(sys.argv[9]) if len(sys.argv) > 9 else 0.1
    hold_time = float(sys.argv[10]) if len(sys.argv) > 10 else 0.5

    rospy.init_node("goal_sender", anonymous=True, disable_signals=True)

    target_pt = {"x": tx, "y": ty, "z": tz}
    reached = {
        "flag": False,
        "last_dist": float("inf"),
        "last_speed": float("inf"),
        "stable_start": None,
    }
    fsm_signals = {"traj_done": False, "goal_abandoned": False}

    # 1. 先订阅 /traj_done 等信号
    sub = rospy.Subscriber(
        odom_topic,
        Odometry,
        odom_callback(
            target_pt, reached, fsm_signals, dist_threshold, vel_threshold, hold_time
        ),
        queue_size=1,
    )
    traj_done_sub = rospy.Subscriber(
        "/traj_done",
        Bool,
        traj_done_callback(fsm_signals),
        queue_size=1,
    )
    goal_abandoned_sub = rospy.Subscriber(
        "/goal_abandoned",
        Bool,
        goal_abandoned_callback(fsm_signals),
        queue_size=1,
    )
    goal_adjusted_sub = rospy.Subscriber(
        "/goal_adjusted",
        PoseStamped,
        goal_adjusted_callback(target_pt, fsm_signals, reached),
        queue_size=1,
    )

    # 2. 发送目标点
    pub = rospy.Publisher("/uav_actions", PoseStamped, queue_size=1, latch=True)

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

    rospy.loginfo(
        "目标点已发送: (%.3f, %.3f, %.3f) yaw=%.3f  |  "
        "等待减速停稳 (dist<%.2fm, speed<%.2fm/s, hold=%.1fs)..."
        % (tx, ty, tz, yaw, dist_threshold, vel_threshold, hold_time)
    )

    rospy.sleep(0.5)

    # 3. 等待到达
    reached_pub = rospy.Publisher("/target_reached", Bool, queue_size=1, latch=True)
    rate = rospy.Rate(10)
    last_log = rospy.Time.now()

    while not rospy.is_shutdown():
        if fsm_signals["goal_abandoned"]:
            rospy.logerr("FSM 已放弃当前目标，goal_sender 提前退出!")
            sys.exit(1)

        if reached["flag"]:
            reached_pub.publish(Bool(data=True))
            rospy.loginfo(
                "已减速停稳并到达目标点! 距离=%.3fm < %.2fm, 速度=%.3fm/s < %.2fm/s"
                % (
                    reached["last_dist"],
                    dist_threshold,
                    reached["last_speed"],
                    vel_threshold,
                )
            )
            sys.exit(0)

        if (rospy.Time.now() - last_log).to_sec() > 3.0:
            rospy.loginfo(
                "等待中... 距离=%.3fm 速度=%.3fm/s traj_done=%s"
                % (
                    reached["last_dist"],
                    reached["last_speed"],
                    fsm_signals["traj_done"],
                )
            )
            last_log = rospy.Time.now()

        rate.sleep()


if __name__ == "__main__":
    main()
