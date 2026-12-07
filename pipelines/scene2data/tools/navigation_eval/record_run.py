#!/usr/bin/env python3
"""导航实验记录器与结果归类（导入时不依赖 ROS）。

实验开关由 ZW_NAV_EVAL_DIR 控制：collect_scene 为每个 cycle 创建
<experiment>/runs/<run_id>/，记录器写 odom.csv、events.jsonl、run.json；
collect_scene 另写 collection.json 记录退出码。归类按 run 保留首次结果。
"""

import argparse
import csv
import hashlib
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

RUN_SCHEMA = "zero-foundry/navigation-run-v1"
COLLECTION_SCHEMA = "zero-foundry/collection-run-v1"
EVENT_SCHEMA = "zero-foundry/navigation-event-v1"
LIFECYCLE_SCHEMA = "zero-foundry/navigation-lifecycle-v1"
EVENT_TOPIC = "/collection/navigation_event"
ODOM_TOPIC = "/super/sim/lidar_slam/odom"
CLOUD_TOPIC = "/super/sim/cloud_registered"

ODOM_HEADER = (
    "recv_time",
    "stamp",
    "x",
    "y",
    "z",
    "qx",
    "qy",
    "qz",
    "qw",
    "vx",
    "vy",
    "vz",
)

EXIT_RESULTS = {
    0: "complete",
    1: "timeout",
    2: "collection_failed",
    3: "planner_crash",
    4: "plan_failed",
    5: "renderer_failed",
    20: "missing_data",
    21: "plan_timeout",
    22: "plan_validation_failed",
    99: "interrupted",
    130: "interrupted",
}


class LifecycleWriter:
    """实验生命周期事件；wall time 与系统 monotonic 同时落盘。"""

    def __init__(self, path, run_id, group_id="", cycle=0, source="record_run"):
        self.path = Path(path)
        self.run_id = str(run_id or "")
        match = re.search(r"_g(\d+)_c(\d+)_", self.run_id)
        self.group_id = str(group_id or (match.group(1) if match else ""))
        self.cycle = int(cycle or (match.group(2) if match else 0))
        self.source = source
        self._written = set()

    def write(self, event, details=None, ros_stamp=None, once=False):
        if once and event in self._written:
            return None
        self._written.add(event)
        payload = {
            "schema": LIFECYCLE_SCHEMA,
            "run_id": self.run_id,
            "group_id": self.group_id,
            "cycle": self.cycle,
            "event": event,
            "stamp": time.time(),
            "monotonic": time.monotonic(),
            "ros_stamp": ros_stamp,
            "source": self.source,
            "details": details or {},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return payload


def build_event(event, run_id, target_index=0, requested=None, adjusted=None, details=None, stamp=None):
    """构造 /collection/navigation_event 的 JSON 载荷。"""
    return {
        "schema": EVENT_SCHEMA,
        "run_id": run_id,
        "target_index": target_index,
        "event": event,
        "requested": requested,
        "adjusted": adjusted,
        "details": details or {},
        "stamp": stamp if stamp is not None else time.time(),
    }


class NavigationEventPublisher:
    """惰性创建 ROS Publisher，保持模块可在宿主机无 ROS 导入。"""

    def __init__(self, topic, run_id, target_index=0):
        import rospy
        from std_msgs.msg import String

        self._rospy = rospy
        self._string = String
        self._topic = topic
        self._run_id = run_id
        self._target_index = int(target_index)
        self._publisher = rospy.Publisher(topic, String, queue_size=10)

    def wait_for_subscriber(self, timeout=2.0):
        deadline = time.time() + timeout
        while time.time() < deadline and self._publisher.get_num_connections() == 0:
            time.sleep(0.05)

    def publish(self, event, requested=None, adjusted=None, details=None, target_index=None):
        payload = build_event(
            event,
            run_id=self._run_id,
            target_index=self._target_index if target_index is None else int(target_index),
            requested=requested,
            adjusted=adjusted,
            details=details,
            stamp=self._rospy.Time.now().to_sec() if self._rospy is not None else None,
        )
        message = self._string()
        message.data = json.dumps(payload, ensure_ascii=False)
        self._publisher.publish(message)
        return payload


def format_odom_row(msg, recv_time):
    """把 Odometry 转成 odom.csv 的一行（保留原始 ROS 时间戳和接收时间）。"""
    position = msg.pose.pose.position
    orientation = msg.pose.pose.orientation
    linear = msg.twist.twist.linear
    return [
        recv_time,
        msg.header.stamp.to_sec(),
        position.x,
        position.y,
        position.z,
        orientation.x,
        orientation.y,
        orientation.z,
        orientation.w,
        linear.x,
        linear.y,
        linear.z,
    ]


def _sha256(path):
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def write_run_metadata(out_dir, run_id, task, offset, odom_topic=ODOM_TOPIC):
    """写 run.json 初始版本；记录 task/offset 摘要用于来源追溯。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task = Path(task) if task else None
    offset = Path(offset) if offset else None
    payload = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "out_dir": str(out_dir),
        "task_file": str(task) if task else "",
        "task_sha256": _sha256(task),
        "offset_file": str(offset) if offset else "",
        "offset_sha256": _sha256(offset),
        "odom_topic": odom_topic,
        "event_topic": EVENT_TOPIC,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "finished_at": None,
        "recorder_status": "running",
        "odom_rows": 0,
        "event_count": 0,
    }
    _write_json_atomic(out_dir / "run.json", payload)
    return payload


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_events(run_dir):
    path = Path(run_dir) / "events.jsonl"
    events = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    events.append(event)
    except OSError:
        pass
    return events


def count_odom_rows(run_dir):
    path = Path(run_dir) / "odom.csv"
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = sum(1 for _ in csv.reader(handle))
    except OSError:
        return 0
    return max(0, rows - 1)


def _exit_result(exit_code):
    if exit_code is None:
        return "missing_data"
    try:
        return EXIT_RESULTS.get(int(exit_code), "failed")
    except (TypeError, ValueError):
        return "failed"


def classify_run(run_dir):
    """把一个 run 目录归成按目标分段的 attempts，保留请求/调整目标和首次结果。"""
    run_dir = Path(run_dir)
    collection = read_json(run_dir / "collection.json", {}) or {}
    events = read_events(run_dir)
    odom_rows = count_odom_rows(run_dir)
    missing_odom = odom_rows == 0
    exit_result = _exit_result(collection.get("exit_code"))
    exit_code = collection.get("exit_code")

    attempts = []
    current = None

    def close_current():
        nonlocal current
        if current is not None:
            attempts.append(current)
            current = None

    for event in events:
        kind = event.get("event")
        if kind == "goal_published":
            close_current()
            current = {
                "target_index": event.get("target_index"),
                "requested": event.get("requested"),
                "adjusted": None,
                "result": None,
                "reached_event": False,
                "adjusted_flag": False,
                "events": [kind],
            }
            continue
        if current is None:
            continue
        current["events"].append(kind)
        if kind == "goal_adjusted":
            current["adjusted"] = event.get("adjusted")
            current["adjusted_flag"] = True
        elif kind == "reached":
            current["reached_event"] = True
            details = event.get("details") or {}
            adjusted = bool(details.get("adjusted")) or current["adjusted_flag"]
            current["result"] = "reached_adjusted" if adjusted else "reached_requested"
        elif kind == "goal_abandoned":
            current["result"] = "goal_abandoned"
    close_current()

    if not attempts:
        attempts = [
            {
                "target_index": None,
                "requested": None,
                "adjusted": None,
                "result": exit_result if exit_code not in (None, 0) else "missing_data",
                "reached_event": False,
                "adjusted_flag": False,
                "events": [],
            }
        ]
    else:
        for attempt in attempts:
            if attempt["result"] is None:
                attempt["result"] = exit_result if exit_code not in (None, 0) else "missing_data"

    if missing_odom:
        for attempt in attempts:
            attempt["event_result"] = attempt["result"]
            attempt["result"] = "missing_data"

    return {
        "run_id": collection.get("run_id") or run_dir.name,
        "run_dir": str(run_dir),
        "collection": collection,
        "odom_rows": odom_rows,
        "missing_odom": missing_odom,
        "attempts": attempts,
    }


def iter_run_dirs(experiment_dir):
    runs = Path(experiment_dir) / "runs"
    if not runs.is_dir():
        return []
    return sorted(path for path in runs.iterdir() if path.is_dir())


def first_attempt_results(experiment_dir):
    """按 (group_id, target_index) 保留最早 cycle 的结果，重试成功不覆盖首败。"""
    firsts = {}
    for run_dir in iter_run_dirs(experiment_dir):
        classified = classify_run(run_dir)
        collection = classified["collection"] or {}
        group_id = str(collection.get("group_id") or "")
        try:
            cycle = int(collection.get("cycle") or 0)
        except (TypeError, ValueError):
            cycle = 0
        for attempt in classified["attempts"]:
            key = (group_id, attempt["target_index"])
            entry = dict(attempt)
            entry.update(
                {
                    "run_id": classified["run_id"],
                    "run_dir": str(run_dir),
                    "cycle": cycle,
                    "collection": collection,
                    "odom_rows": classified["odom_rows"],
                    "missing_odom": classified["missing_odom"],
                }
            )
            previous = firsts.get(key)
            if previous is None or cycle < previous["cycle"]:
                firsts[key] = entry
    return firsts


class RunRecorder:
    def __init__(
        self,
        out_dir,
        task,
        offset,
        run_id,
        odom_topic,
        event_topic,
        duration=None,
        cloud_topic=CLOUD_TOPIC,
    ):
        self.out_dir = Path(out_dir)
        self.task = task
        self.offset = offset
        self.run_id = run_id
        self.odom_topic = odom_topic
        self.event_topic = event_topic
        self.cloud_topic = cloud_topic
        self.duration = duration
        self.lifecycle = LifecycleWriter(
            self.out_dir / "lifecycle.jsonl", run_id=run_id, source="record_run"
        )
        self.stop_file = self.out_dir / "recorder_stop"
        self.ready_file = self.out_dir / "recorder_ready"
        self.stopped_file = self.out_dir / "recorder_stopped"
        self._stop = False
        self._odom_rows = 0
        self._event_count = 0
        self._lock = None
        self._odom_handle = None
        self._events_handle = None

    def _request_stop(self, signum, frame):
        self._stop = True

    def _on_odom(self, msg):
        row = format_odom_row(msg, time.time())
        with self._lock:
            self._odom_writer.writerow(row)
            self._odom_handle.flush()
            self._odom_rows += 1
            self.lifecycle.write(
                "first_odom",
                details={"rows": self._odom_rows},
                ros_stamp=row[1],
                once=True,
            )

    def _on_cloud(self, msg):
        with self._lock:
            self.lifecycle.write(
                "first_cloud",
                details={
                    "topic": self.cloud_topic,
                    "width": getattr(msg, "width", None),
                    "height": getattr(msg, "height", None),
                    "point_step": getattr(msg, "point_step", None),
                    "point_count": int(getattr(msg, "width", 0) or 0)
                    * int(getattr(msg, "height", 0) or 0),
                },
                ros_stamp=msg.header.stamp.to_sec() if getattr(msg, "header", None) else None,
                once=True,
            )

    def _on_traj_done(self, msg):
        with self._lock:
            self.lifecycle.write(
                "fsm_traj_done",
                details={"data": bool(getattr(msg, "data", False))},
                ros_stamp=msg.header.stamp.to_sec() if getattr(msg, "header", None) else None,
            )

    def _on_event(self, msg):
        try:
            payload = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(payload, dict):
            return
        payload.setdefault("recv_time", time.time())
        with self._lock:
            self._events_handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._events_handle.flush()
            self._event_count += 1

    def _write_status(self, status):
        payload = read_json(self.out_dir / "run.json", {}) or {}
        payload.update(
            {
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "recorder_status": status,
                "odom_rows": self._odom_rows,
                "event_count": self._event_count,
            }
        )
        _write_json_atomic(self.out_dir / "run.json", payload)

    def run(self):
        import threading

        import rosgraph
        import rospy
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Bool, String

        self._lock = threading.Lock()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        write_run_metadata(self.out_dir, self.run_id, self.task, self.offset, self.odom_topic)
        self._odom_handle = (self.out_dir / "odom.csv").open("w", newline="", encoding="utf-8")
        self._events_handle = (self.out_dir / "events.jsonl").open("w", encoding="utf-8")
        self._odom_writer = csv.writer(self._odom_handle)
        self._odom_writer.writerow(ODOM_HEADER)
        self._odom_handle.flush()

        master_deadline = time.time() + 15.0
        while not rosgraph.is_master_online() and time.time() < master_deadline:
            time.sleep(0.2)
        rospy.init_node("navigation_recorder", anonymous=True, disable_signals=True)
        signal.signal(signal.SIGTERM, self._request_stop)
        signal.signal(signal.SIGINT, self._request_stop)
        rospy.Subscriber(self.odom_topic, Odometry, self._on_odom, queue_size=50)
        rospy.Subscriber(self.event_topic, String, self._on_event, queue_size=100)
        rospy.Subscriber(self.cloud_topic, PointCloud2, self._on_cloud, queue_size=1)
        rospy.Subscriber("/super/fsm/traj_done", Bool, self._on_traj_done, queue_size=10)
        rospy.sleep(0.2)
        self.ready_file.write_text(str(os.getpid()) + "\n", encoding="utf-8")
        self.lifecycle.write(
            "recorder_ready",
            details={"odom_topic": self.odom_topic, "cloud_topic": self.cloud_topic},
        )

        started = time.time()
        status = "stopped"
        try:
            while not self._stop:
                if self.stop_file.exists():
                    break
                if self.duration is not None and time.time() - started >= self.duration:
                    status = "timeout"
                    break
                if rospy.is_shutdown():
                    status = "shutdown"
                    break
                time.sleep(0.1)
        finally:
            self.lifecycle.write(
                "recorder_stopping",
                details={"status": status, "odom_rows": self._odom_rows},
            )
            self._odom_handle.close()
            self._events_handle.close()
            self._write_status(status)
            self.stopped_file.write_text(status + "\n", encoding="utf-8")
            self.lifecycle.write(
                "recorder_stopped",
                details={"status": status, "odom_rows": self._odom_rows},
            )
        return 0


def main():
    parser = argparse.ArgumentParser(description="导航实验记录器")
    parser.add_argument("--out", required=True, help="run 目录")
    parser.add_argument("--task", default="", help="本 cycle 的 task.txt")
    parser.add_argument("--offset", default="", help="本 cycle 的 offset.txt")
    parser.add_argument("--run-id", default="", help="run 标识；默认取目录名")
    parser.add_argument("--odom-topic", default=ODOM_TOPIC)
    parser.add_argument("--event-topic", default=EVENT_TOPIC)
    parser.add_argument("--cloud-topic", default=CLOUD_TOPIC)
    parser.add_argument("--duration", type=float, default=None, help="最长记录时间（秒）")
    args = parser.parse_args()

    out_dir = Path(args.out)
    run_id = args.run_id or out_dir.name
    recorder = RunRecorder(
        out_dir=out_dir,
        task=args.task,
        offset=args.offset,
        run_id=run_id,
        odom_topic=args.odom_topic,
        event_topic=args.event_topic,
        cloud_topic=args.cloud_topic,
        duration=args.duration,
    )
    return recorder.run()


if __name__ == "__main__":
    sys.exit(main())
