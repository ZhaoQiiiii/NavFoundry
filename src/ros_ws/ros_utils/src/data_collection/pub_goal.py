#!/usr/bin/env python3

import math
import random
import sys

import rospy
import tf.transformations
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool


class GoalSender:
    """发送目标点并等待无人机到达。

    状态（target_pt / reached / fsm_signals）均为实例属性，替代旧版的闭包共享模式。
    """

    def __init__(self, tx, ty, tz, yaw, odom_topic, dist_threshold, vel_threshold, hold_time, face_center=None):
        self.target_pt = {"x": tx, "y": ty, "z": tz}
        self.yaw = yaw
        self.odom_topic = odom_topic
        self.dist_threshold = dist_threshold
        self.vel_threshold = vel_threshold
        self.hold_time = hold_time
        self.face_center = face_center  # (cx, cy, cz) or None

        self.reached = {
            "flag": False,
            "last_dist": float("inf"),
            "last_speed": float("inf"),
            "stable_start": None,
        }
        self.fsm_signals = {"traj_done": False, "goal_abandoned": False}

    def set_target(self, tx, ty, tz, yaw):
        """连续模式：更新目标点并重置到达状态"""
        self.target_pt = {"x": tx, "y": ty, "z": tz}
        self.yaw = yaw
        self.reached["flag"] = False
        self.reached["last_dist"] = float("inf")
        self.reached["last_speed"] = float("inf")
        self.reached["stable_start"] = None
        self.fsm_signals["traj_done"] = False
        self.fsm_signals["goal_abandoned"] = False

    def _publish_face_center(self, active):
        """active=True → publish center; active=False → clear with z=NaN"""
        if self.face_center is None:
            return
        pub = rospy.Publisher("/planning/face_target_center", PointStamped, queue_size=1, latch=True)
        msg = PointStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "world"
        if active:
            msg.point.x, msg.point.y, msg.point.z = self.face_center
            rospy.loginfo("face_center 已激活: (%.3f, %.3f, %.3f)", *self.face_center)
        else:
            msg.point.x, msg.point.y = 0.0, 0.0
            msg.point.z = float("nan")
            rospy.loginfo("face_center 已清除")
        pub.publish(msg)

    # ---- ROS callbacks ----

    def odom_callback(self, msg: Odometry):
        """里程计回调：计算距离/速度，三条件满足后置 reached["flag"]"""
        p = msg.pose.pose.position
        v = msg.twist.twist.linear
        d = math.sqrt(
            (p.x - self.target_pt["x"]) ** 2 + (p.y - self.target_pt["y"]) ** 2 + (p.z - self.target_pt["z"]) ** 2
        )
        speed = math.sqrt(v.x**2 + v.y**2 + v.z**2)
        self.reached["last_dist"] = d
        self.reached["last_speed"] = speed

        if d < self.dist_threshold and speed < self.vel_threshold and self.fsm_signals["traj_done"]:
            if self.reached["stable_start"] is None:
                self.reached["stable_start"] = rospy.Time.now()
            elif (rospy.Time.now() - self.reached["stable_start"]).to_sec() >= self.hold_time:
                self.reached["flag"] = True
        else:
            self.reached["stable_start"] = None

    def traj_done_callback(self, msg: Bool):
        """FSM 轨迹执行完毕"""
        if msg.data:
            self.fsm_signals["traj_done"] = True
            rospy.loginfo("收到 /traj_done 信号 (FSM 轨迹执行完毕)!")

    def goal_abandoned_callback(self, msg: Bool):
        """FSM 放弃当前目标"""
        if msg.data:
            self.fsm_signals["goal_abandoned"] = True
            rospy.logwarn("收到 /goal_abandoned 信号 (FSM 放弃当前目标)!")

    def goal_adjusted_callback(self, msg: PoseStamped):
        """FSM 因障碍物调整目标点 → 更新判定坐标，重置 traj_done"""
        nx, ny, nz = msg.pose.position.x, msg.pose.position.y, msg.pose.position.z
        if (
            abs(nx - self.target_pt["x"]) < 1e-6
            and abs(ny - self.target_pt["y"]) < 1e-6
            and abs(nz - self.target_pt["z"]) < 1e-6
        ):
            return

        offset = math.sqrt(
            (nx - self.target_pt["x"]) ** 2 + (ny - self.target_pt["y"]) ** 2 + (nz - self.target_pt["z"]) ** 2
        )
        rospy.loginfo(
            "FSM 调整目标点: (%.3f, %.3f, %.3f) → (%.3f, %.3f, %.3f) 偏移 %.3fm",
            self.target_pt["x"],
            self.target_pt["y"],
            self.target_pt["z"],
            nx,
            ny,
            nz,
            offset,
        )
        self.target_pt["x"], self.target_pt["y"], self.target_pt["z"] = nx, ny, nz
        self.fsm_signals["traj_done"] = False
        self.reached["stable_start"] = None

    # ---- 主流程 ----

    def run(self):
        rospy.init_node("goal_sender", anonymous=True, disable_signals=True)

        # Subscribers
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)
        rospy.Subscriber("/traj_done", Bool, self.traj_done_callback, queue_size=1)
        rospy.Subscriber("/goal_abandoned", Bool, self.goal_abandoned_callback, queue_size=1)
        rospy.Subscriber("/goal_adjusted", PoseStamped, self.goal_adjusted_callback, queue_size=1)

        # Publisher
        pub = rospy.Publisher("/uav_actions", PoseStamped, queue_size=1, latch=True)

        goal = PoseStamped()
        goal.header.stamp = rospy.Time.now()
        goal.header.frame_id = "world"
        goal.pose.position.x = self.target_pt["x"]
        goal.pose.position.y = self.target_pt["y"]
        goal.pose.position.z = self.target_pt["z"]
        q = tf.transformations.quaternion_from_euler(0, 0, self.yaw)
        goal.pose.orientation.x = q[0]
        goal.pose.orientation.y = q[1]
        goal.pose.orientation.z = q[2]
        goal.pose.orientation.w = q[3]
        pub.publish(goal)

        self._publish_face_center(True)

        rospy.loginfo(
            "目标点已发送: (%.3f, %.3f, %.3f) yaw=%.3f  |  "
            "等待减速停稳 (dist<%.2fm, speed<%.2fm/s, hold=%.1fs)..."
            % (
                self.target_pt["x"],
                self.target_pt["y"],
                self.target_pt["z"],
                self.yaw,
                self.dist_threshold,
                self.vel_threshold,
                self.hold_time,
            )
        )

        rospy.sleep(0.5)

        # 等待到达
        reached_pub = rospy.Publisher("/target_reached", Bool, queue_size=1)
        rate = rospy.Rate(10)
        last_log = rospy.Time.now()

        while not rospy.is_shutdown():
            if self.fsm_signals["goal_abandoned"]:
                self._publish_face_center(False)
                rospy.logerr("FSM 已放弃当前目标，goal_sender 提前退出!")
                sys.exit(1)

            if self.reached["flag"]:
                self._publish_face_center(False)
                reached_pub.publish(Bool(data=True))
                rospy.loginfo(
                    "已减速停稳并到达目标点! 距离=%.3fm < %.2fm, 速度=%.3fm/s < %.2fm/s"
                    % (
                        self.reached["last_dist"],
                        self.dist_threshold,
                        self.reached["last_speed"],
                        self.vel_threshold,
                    )
                )
                sys.exit(0)

            if (rospy.Time.now() - last_log).to_sec() > 3.0:
                rospy.loginfo(
                    "等待中... 距离=%.3fm 速度=%.3fm/s traj_done=%s"
                    % (
                        self.reached["last_dist"],
                        self.reached["last_speed"],
                        self.fsm_signals["traj_done"],
                    )
                )
                last_log = rospy.Time.now()

            rate.sleep()

    def run_continuous(self, targets):
        """连续模式：顺序发送多个目标点，到达一个后重置并发送下一个"""
        rospy.init_node("goal_sender", anonymous=True, disable_signals=True)

        # Subscribers
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)
        rospy.Subscriber("/traj_done", Bool, self.traj_done_callback, queue_size=1)
        rospy.Subscriber("/goal_abandoned", Bool, self.goal_abandoned_callback, queue_size=1)
        rospy.Subscriber("/goal_adjusted", PoseStamped, self.goal_adjusted_callback, queue_size=1)

        # Publisher
        pub = rospy.Publisher("/uav_actions", PoseStamped, queue_size=1, latch=True)
        reached_pub = rospy.Publisher("/target_reached", Bool, queue_size=1)

        total = len(targets)
        self._publish_face_center(True)
        for idx, (tx, ty, tz, yr, yaw_val) in enumerate(targets):
            self.set_target(tx, ty, tz, yaw_val)

            goal = PoseStamped()
            goal.header.stamp = rospy.Time.now()
            goal.header.frame_id = "world"
            goal.pose.position.x = tx
            goal.pose.position.y = ty
            goal.pose.position.z = tz
            q = tf.transformations.quaternion_from_euler(0, 0, yaw_val)
            goal.pose.orientation.x = q[0]
            goal.pose.orientation.y = q[1]
            goal.pose.orientation.z = q[2]
            goal.pose.orientation.w = q[3]
            pub.publish(goal)

            rospy.loginfo(
                "[%d/%d] 目标点已发送: (%.3f, %.3f, %.3f) yaw=%.3f"
                % (idx + 1, total, tx, ty, tz, yaw_val)
            )

            rospy.sleep(0.5)

            # 等待到达
            rate = rospy.Rate(10)
            last_log = rospy.Time.now()

            while not rospy.is_shutdown():
                if self.fsm_signals["goal_abandoned"]:
                    rospy.logwarn("[%d/%d] FSM 放弃当前目标，跳过" % (idx + 1, total))
                    break

                if self.reached["flag"]:
                    reached_pub.publish(Bool(data=True))
                    rospy.loginfo(
                        "[%d/%d] 已到达目标点! 距离=%.3fm 速度=%.3fm/s"
                        % (idx + 1, total, self.reached["last_dist"], self.reached["last_speed"])
                    )
                    break

                if (rospy.Time.now() - last_log).to_sec() > 3.0:
                    rospy.loginfo(
                        "[%d/%d] 等待中... 距离=%.3fm 速度=%.3fm/s traj_done=%s"
                        % (idx + 1, total, self.reached["last_dist"], self.reached["last_speed"],
                           self.fsm_signals["traj_done"])
                    )
                    last_log = rospy.Time.now()

                rate.sleep()

        self._publish_face_center(False)
        rospy.loginfo("全部 %d 个目标点已完成!" % total)
        sys.exit(0)


def random_target_mode():
    """--center / --range 模式：在一次 Python 进程内完成随机采样 + 目标发送"""
    import argparse

    parser = argparse.ArgumentParser(description="发送目标点并等待无人机到达")
    parser.add_argument(
        "--center", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="目标区域中心坐标"
    )
    parser.add_argument(
        "--range",
        type=float,
        nargs=3,
        default=[0.2, 0.2, 0.2],
        metavar=("XR", "YR", "ZR"),
        help="各轴随机偏移半径 (默认: 0.2 0.2 0.2)",
    )
    parser.add_argument("--yaw", type=float, default=0.0, help="目标姿态角度 (默认: 0.0)")
    parser.add_argument("--odom_topic", type=str, default="/drone_0_visual_slam/odom")
    parser.add_argument("--dist_threshold", type=float, default=0.3)
    parser.add_argument("--vel_threshold", type=float, default=0.1)
    parser.add_argument("--hold_time", type=float, default=0.5)
    parser.add_argument("--face-center", type=float, nargs=3, default=None,
                        metavar=("CX", "CY", "CZ"), help="物体中心坐标 (orbit 模式)")
    args = parser.parse_args()

    cx, cy, cz = args.center
    rx, ry, rz = args.range

    ox = random.uniform(-rx, rx)
    oy = random.uniform(-ry, ry)
    oz = random.uniform(-rz, rz)

    tx = round(cx + ox, 3)
    ty = round(cy + oy, 3)
    tz = round(cz + oz, 3)

    print(f"基础目标点: X={cx}, Y={cy}, Z={cz}, Yaw={args.yaw}")
    print(f"随机偏移量: Offset_X={ox:.3f}, Offset_Y={oy:.3f}, Offset_Z={oz:.3f}")
    print(f"最终目标点: Final_X={tx}, Final_Y={ty}, Final_Z={tz}, Yaw={args.yaw}\n")

    fc = tuple(args.face_center) if args.face_center else None
    gs = GoalSender(tx, ty, tz, args.yaw, args.odom_topic, args.dist_threshold, args.vel_threshold, args.hold_time,
                    face_center=fc)
    gs.run()


def exact_target_mode():
    """位置参数模式（向后兼容）"""
    if len(sys.argv) < 5:
        print(
            "用法: python3 pub_goal.py <x> <y> <z> <yaw> " "[odom_topic] [dist_threshold] [vel_threshold] [hold_time]"
        )
        print("或:   python3 pub_goal.py --center X Y Z --range XR YR ZR [--yaw YAW] ...")
        sys.exit(2)

    tx = float(sys.argv[1])
    ty = float(sys.argv[2])
    tz = float(sys.argv[3])
    yaw = float(sys.argv[4])

    odom_topic = sys.argv[5] if len(sys.argv) > 5 else "/drone_0_visual_slam/odom"
    dist_threshold = float(sys.argv[6]) if len(sys.argv) > 6 else 0.3
    vel_threshold = float(sys.argv[7]) if len(sys.argv) > 7 else 0.1
    hold_time = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5
    fc = _parse_face_center_from_argv()

    gs = GoalSender(tx, ty, tz, yaw, odom_topic, dist_threshold, vel_threshold, hold_time, face_center=fc)
    gs.run()


def _parse_face_center_from_argv():
    """从 sys.argv 中提取 --face-center cx cy cz，返回 (cx,cy,cz) 或 None"""
    try:
        idx = sys.argv.index("--face-center")
        return (float(sys.argv[idx + 1]), float(sys.argv[idx + 2]), float(sys.argv[idx + 3]))
    except (ValueError, IndexError):
        return None


def continuous_mode():
    """--continuous --stdin 模式：从 stdin 读取全部目标点，顺序发送"""
    targets = []
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            print("警告: 跳过格式不正确的行: %s" % line)
            continue
        tx = float(parts[0])
        ty = float(parts[1])
        tz = float(parts[2])
        yr = float(parts[3])
        # parts[4], parts[5] are y_range, z_range (ignored in continuous mode)
        yaw_val = float(parts[6])
        targets.append((tx, ty, tz, yr, yaw_val))

    if not targets:
        print("错误: stdin 中没有有效的目标点数据!")
        sys.exit(1)

    print("从 stdin 读取到 %d 个目标点" % len(targets))
    fc = _parse_face_center_from_argv()
    gs = GoalSender(targets[0][0], targets[0][1], targets[0][2], targets[0][4],
                    "/drone_0_visual_slam/odom", 0.3, 0.1, 0.5, face_center=fc)
    gs.run_continuous(targets)


def main():
    if "--continuous" in sys.argv:
        continuous_mode()
    elif "--center" in sys.argv:
        random_target_mode()
    else:
        exact_target_mode()


if __name__ == "__main__":
    main()
