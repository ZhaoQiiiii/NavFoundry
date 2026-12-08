#!/usr/bin/env python3

import math
import os
import random
import sys

import rospy
import tf.transformations
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool

NAV_EVAL_TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "navigation_eval")
if NAV_EVAL_TOOLS not in sys.path:
    sys.path.insert(0, NAV_EVAL_TOOLS)
from record_run import NavigationEventPublisher
from goal_watchdog import (
    GOAL_UNREACHABLE_EXIT,
    failure_position,
    record_target_failure,
    watchdog_from_env,
)

NAVIGATION_EVENT_TOPIC = "/collection/navigation_event"


def eval_run_id():
    return os.environ.get("NAV_RUN_ID") or os.path.basename(os.environ.get("NAV_EVAL_DIR", "run"))


def eval_target_index(default=0):
    try:
        return int(os.environ.get("NAV_TARGET_INDEX", default))
    except (TypeError, ValueError):
        return default


class GoalSender:
    def __init__(self, tx, ty, tz, yaw, odom_topic, dist_threshold, vel_threshold, hold_time, face_center=None,
                 target_index=0):
        self.target_pt = {"x": tx, "y": ty, "z": tz}
        self.requested_pt = dict(self.target_pt)
        self.yaw = yaw
        self.odom_topic = odom_topic
        self.dist_threshold = dist_threshold
        self.vel_threshold = vel_threshold
        self.hold_time = hold_time
        self.face_center = face_center  # (cx, cy, cz) or None
        self.target_index = target_index
        self.adjusted = False
        self.eval_publisher = None

        self.reached = {
            "flag": False,
            "last_dist": float("inf"),
            "last_speed": float("inf"),
            "stable_start": None,
        }
        self.fsm_signals = {"traj_done": False, "goal_abandoned": False}
        self._watchdog_reset = True

    def publish_navigation_event(self, event, requested=None, adjusted=None, details=None, target_index=None):
        if self.eval_publisher is None:
            return
        try:
            self.eval_publisher.publish(
                event,
                requested=self.requested_pt if requested is None else requested,
                adjusted=adjusted,
                details=details,
                target_index=self.target_index if target_index is None else target_index,
            )
        except Exception as exc:  # 事件记录失败不能影响采集控制
            rospy.logwarn("导航实验事件发布失败: %s", exc)

    def publish_face_center(self, active):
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
        self.reached["last_position"] = (p.x, p.y, p.z)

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
            rospy.loginfo("收到 /super/fsm/traj_done 信号 (FSM 轨迹执行完毕)!")

    def goal_abandoned_callback(self, msg: Bool):
        """FSM 放弃当前目标"""
        if msg.data:
            self.fsm_signals["goal_abandoned"] = True
            rospy.logwarn("收到 /super/fsm/goal_abandoned 信号 (FSM 放弃当前目标)!")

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
        self.adjusted = True
        self.fsm_signals["traj_done"] = False
        self.reached["stable_start"] = None
        self._watchdog_reset = True
        self.publish_navigation_event(
            "goal_adjusted",
            adjusted=dict(self.target_pt),
            details={"offset": offset, "adjusted": True},
        )

    def run(self):
        rospy.init_node("goal_sender", anonymous=True, disable_signals=True)
        self._setup_and_publish()
        self._wait_loop()

    def _setup_and_publish(self):
        if os.environ.get("NAV_EVAL_DIR"):
            self.eval_publisher = NavigationEventPublisher(
                NAVIGATION_EVENT_TOPIC,
                run_id=eval_run_id(),
                target_index=self.target_index,
            )
            self.eval_publisher.wait_for_subscriber()

        # Subscribers
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)
        rospy.Subscriber("/super/fsm/traj_done", Bool, self.traj_done_callback, queue_size=1)
        rospy.Subscriber("/super/fsm/goal_abandoned", Bool, self.goal_abandoned_callback, queue_size=1)
        rospy.Subscriber("/super/fsm/goal_adjusted", PoseStamped, self.goal_adjusted_callback, queue_size=1)

        # Publisher
        pub = rospy.Publisher("/goal_pos", PoseStamped, queue_size=1, latch=True)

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
        self.publish_navigation_event("goal_published", details={"yaw": self.yaw})

        self.publish_face_center(True)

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

    def wait(self):
        """等待已发布的最后一个目标点到达（不重新 init_node，不重新 publish）"""
        self._wait_loop()

    def _record_failure(self, reason, center=None, **details):
        position = failure_position(
            center, self.target_pt, self.reached.get("last_position"))
        if isinstance(position, dict):
            x, y, z = position["x"], position["y"], position["z"]
        else:
            x, y, z = position
        try:
            record_target_failure(
                os.environ.get("TARGET_STATE_FILE"),
                {"x": x, "y": y, "z": z},
                reason,
                scene=os.environ.get("TARGET_SCENE_NAME", ""),
                group=os.environ.get("COLLECTION_GROUP_ID", ""),
                target_index=self.target_index,
                **details,
            )
        except OSError as exc:
            rospy.logwarn("目标失败区域记录失败: %s", exc)

    def _wait_loop(self):
        # 等待到达
        reached_pub = rospy.Publisher("/target_reached", Bool, queue_size=1)
        rate = rospy.Rate(10)
        last_log = rospy.Time.now()
        watchdog = watchdog_from_env()
        watchdog.reset(rospy.Time.now().to_sec())

        while not rospy.is_shutdown():
            now = rospy.Time.now().to_sec()
            if self._watchdog_reset:
                watchdog.reset(now)
                self._watchdog_reset = False

            if self.fsm_signals["goal_abandoned"]:
                self._record_failure("fsm_abandoned",
                                     center=self.target_pt,
                                     adjusted=self.adjusted)
                self.publish_navigation_event(
                    "goal_abandoned",
                    adjusted=dict(self.target_pt),
                    details={"adjusted": self.adjusted},
                )
                self.publish_face_center(False)
                rospy.sleep(0.2)
                rospy.logerr("FSM 已放弃当前目标，goal_sender 提前退出!")
                sys.exit(1)

            if not self.reached["flag"] and watchdog.update(
                    self.reached["last_dist"],
                    self.reached["last_speed"],
                    now):
                reason = watchdog.reason or "goal_stalled"
                timeout_s = (
                    watchdog.no_motion_timeout_s
                    if reason == "goal_no_motion" else watchdog.timeout_s
                )
                self._record_failure(
                    reason,
                    distance=self.reached["last_dist"],
                    speed=self.reached["last_speed"],
                    timeout_s=timeout_s,
                )
                self.publish_navigation_event(
                    "goal_unreachable",
                    adjusted=dict(self.target_pt),
                    details={
                        "reason": reason,
                        "distance": self.reached["last_dist"],
                        "speed": self.reached["last_speed"],
                        "timeout_s": timeout_s,
                    },
                )
                self.publish_face_center(False)
                rospy.logerr(
                    "目标点 %.3fs 内无进展 (%s)，判定不可达: 距离=%.3fm 速度=%.3fm/s"
                    % (timeout_s, reason, self.reached["last_dist"],
                       self.reached["last_speed"]))
                sys.exit(GOAL_UNREACHABLE_EXIT)

            if self.reached["flag"]:
                self.publish_navigation_event(
                    "reached",
                    adjusted=dict(self.target_pt),
                    details={
                        "adjusted": self.adjusted,
                        "dist": self.reached["last_dist"],
                        "speed": self.reached["last_speed"],
                        "hold_time": self.hold_time,
                    },
                )
                self.publish_face_center(False)
                reached_pub.publish(Bool(data=True))
                rospy.sleep(0.2)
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


def random_target_mode():
    """--center / --range 模式：在一次 Python 进程内完成随机采样 + 目标发送"""
    import argparse

    parser = argparse.ArgumentParser(description="发送目标点并等待无人机到达")
    parser.add_argument(
        "--center", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="目标区域中心坐标"
    )
    parser.add_argument(
        "--offset",
        type=str,
        default=None,
        metavar="FILE",
        help="统一偏移文件 (offset.txt), 存在则读偏移, 否则偏移=0",
    )
    parser.add_argument("--yaw", type=float, default=0.0, help="目标姿态角度 (默认: 0.0)")
    parser.add_argument("--odom_topic", type=str, default="/super/sim/lidar_slam/odom")
    parser.add_argument("--dist_threshold", type=float, default=0.3)
    parser.add_argument("--vel_threshold", type=float, default=0.1)
    parser.add_argument("--hold_time", type=float, default=0.5)
    parser.add_argument(
        "--face-center", type=float, nargs=3, default=None, metavar=("CX", "CY", "CZ"), help="物体中心坐标 (orbit 模式)"
    )
    args = parser.parse_args()

    cx, cy, cz = args.center

    # 读取统一偏移文件
    ox, oy, oz = 0.0, 0.0, 0.0
    if args.offset and os.path.exists(args.offset):
        with open(args.offset) as f:
            ox, oy, oz = map(float, f.read().strip().split())
        print(f"从 {args.offset} 读取偏移: ({ox:.3f}, {oy:.3f}, {oz:.3f})")

    tx = round(cx + ox, 3)
    ty = round(cy + oy, 3)
    tz = round(cz + oz, 3)

    print(f"基础目标点: X={cx}, Y={cy}, Z={cz}, Yaw={args.yaw}")
    print(f"统一偏移量: Offset_X={ox:.3f}, Offset_Y={oy:.3f}, Offset_Z={oz:.3f}")
    print(f"最终目标点: Final_X={tx}, Final_Y={ty}, Final_Z={tz}, Yaw={args.yaw}\n")

    fc = tuple(args.face_center) if args.face_center else None
    gs = GoalSender(
        tx, ty, tz, args.yaw, args.odom_topic, args.dist_threshold, args.vel_threshold, args.hold_time,
        face_center=fc, target_index=eval_target_index(),
    )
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

    odom_topic = sys.argv[5] if len(sys.argv) > 5 else "/super/sim/lidar_slam/odom"
    dist_threshold = float(sys.argv[6]) if len(sys.argv) > 6 else 0.3
    vel_threshold = float(sys.argv[7]) if len(sys.argv) > 7 else 0.1
    hold_time = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5
    fc = _parse_face_center_from_argv()

    gs = GoalSender(
        tx, ty, tz, yaw, odom_topic, dist_threshold, vel_threshold, hold_time,
        face_center=fc, target_index=eval_target_index(),
    )
    gs.run()


def _parse_face_center_from_argv():
    """从 sys.argv 中提取 --face-center cx cy cz，返回 (cx,cy,cz) 或 None"""
    try:
        idx = sys.argv.index("--face-center")
        return (float(sys.argv[idx + 1]), float(sys.argv[idx + 2]), float(sys.argv[idx + 3]))
    except (ValueError, IndexError):
        return None


def multi_mode():
    """多目标模式: 一次发布全量航点 → /goals_list + /traj_start_trigger → 等最后一个点到达"""
    rospy.init_node("goal_sender", anonymous=True, disable_signals=True)

    # 先读取所有原始航点
    raw_targets = []
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            rospy.logwarn("跳过格式不正确的行: %s", line)
            continue
        tx = float(parts[0])
        ty = float(parts[1])
        tz = float(parts[2])
        dx = float(parts[3])
        dy = float(parts[4])
        dz = float(parts[5])
        yaw_val = float(parts[6])
        raw_targets.append((tx, ty, tz, dx, dy, dz, yaw_val))

    if not raw_targets:
        rospy.logerr("stdin 中没有有效的航点数据!")
        sys.exit(1)

    # 获取统一偏移量: 优先从 shell 写入的文件读取 (起点已同步偏移);
    # 文件不存在则用首个航点的 disturb 自行生成
    offset_file = os.environ.get("OFFSET_FILE", "/tmp/offset.txt")
    if os.path.exists(offset_file):
        with open(offset_file) as f:
            off_x, off_y, off_z = map(float, f.read().strip().split())
        rospy.loginfo("从 %s 读取统一偏移: (%.3f, %.3f, %.3f)", offset_file, off_x, off_y, off_z)
    else:
        _, _, _, d0x, d0y, d0z, _ = raw_targets[0]
        off_x = random.uniform(-d0x, d0x)
        off_y = random.uniform(-d0y, d0y)
        off_z = random.uniform(-d0z, d0z)
        rospy.loginfo("自行生成统一偏移: (%.3f, %.3f, %.3f)", off_x, off_y, off_z)

    # 应用统一偏移
    targets = []
    for tx, ty, tz, _, _, _, yaw_val in raw_targets:
        targets.append((tx + off_x, ty + off_y, tz + off_z, yaw_val))

    rospy.loginfo("从 stdin 读取到 %d 个航点", len(targets))

    fc = _parse_face_center_from_argv()

    # 1. 打包 nav_msgs/Path
    path_msg = Path()
    path_msg.header.frame_id = "world"
    path_msg.header.stamp = rospy.Time.now()
    for tx, ty, tz, yaw_val in targets:
        pose = PoseStamped()
        pose.header.frame_id = "world"
        pose.pose.position.x = tx
        pose.pose.position.y = ty
        pose.pose.position.z = tz
        q = tf.transformations.quaternion_from_euler(0, 0, yaw_val)
        pose.pose.orientation.x = q[0]
        pose.pose.orientation.y = q[1]
        pose.pose.orientation.z = q[2]
        pose.pose.orientation.w = q[3]
        path_msg.poses.append(pose)

    # 2. 发布 /goals_list (latch)
    path_pub = rospy.Publisher("/goals_list", Path, queue_size=1, latch=True)
    path_pub.publish(path_msg)
    rospy.loginfo("已发布 %d 个航点到 /goals_list", len(targets))
    rospy.sleep(0.3)

    # 3. 逐个发送目标：接近当前航点后再发下一个
    odom_topic = "/super/sim/lidar_slam/odom"
    last = targets[-1]
    gs = GoalSender(
        last[0], last[1], last[2], last[3], odom_topic, 0.3, 0.1, 0.5,
        face_center=fc, target_index=len(targets),
    )
    if os.environ.get("NAV_EVAL_DIR"):
        gs.eval_publisher = NavigationEventPublisher(
            NAVIGATION_EVENT_TOPIC, run_id=eval_run_id(), target_index=len(targets)
        )
        gs.eval_publisher.wait_for_subscriber()
    rospy.Subscriber(odom_topic, Odometry, gs.odom_callback, queue_size=1)
    rospy.Subscriber("/super/fsm/traj_done", Bool, gs.traj_done_callback, queue_size=1)
    rospy.Subscriber("/super/fsm/goal_abandoned", Bool, gs.goal_abandoned_callback, queue_size=1)
    rospy.Subscriber("/super/fsm/goal_adjusted", PoseStamped, gs.goal_adjusted_callback, queue_size=1)

    goal_pub = rospy.Publisher("/goal_pos", PoseStamped, queue_size=1, latch=True)
    SWITCH_DIS = 0.3
    sequence = {"idx": 0}

    def publish_waypoint(idx):
        tx, ty, tz, yaw_val = targets[idx]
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
        gs.fsm_signals["traj_done"] = False
        goal_pub.publish(goal)
        gs.publish_navigation_event(
            "goal_published",
            requested={"x": tx, "y": ty, "z": tz},
            details={"yaw": yaw_val, "waypoint_index": idx + 1},
            target_index=idx + 1,
        )
        rospy.loginfo("发送航点 %d/%d: (%.3f, %.3f, %.3f)", idx + 1, len(targets), tx, ty, tz)

    def odom_sequence_callback(msg):
        if sequence["idx"] >= len(targets) - 1:
            return
        p = msg.pose.pose.position
        tx, ty, tz, _ = targets[sequence["idx"]]
        distance = math.sqrt((p.x - tx) ** 2 + (p.y - ty) ** 2 + (p.z - tz) ** 2)
        if distance < SWITCH_DIS:
            sequence["idx"] += 1
            publish_waypoint(sequence["idx"])

    publish_waypoint(0)
    rospy.Subscriber(odom_topic, Odometry, odom_sequence_callback, queue_size=1)
    gs.publish_face_center(True)
    rospy.sleep(0.5)
    gs.wait()


def main():
    if "--multi" in sys.argv:
        multi_mode()
    elif "--center" in sys.argv:
        random_target_mode()
    else:
        exact_target_mode()


if __name__ == "__main__":
    main()
