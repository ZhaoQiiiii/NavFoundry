#!/usr/bin/env python3
"""穿面诊断 trace 的只读解析与关联工具。

只解析结构化 JSONL，不根据 topic 顺序或时间戳猜测身份。planner 查询的
actual_type 保留 free/unknown/occupied/out_of_map；命令只关联实际提交过的
trajectory_version，未提交候选不会进入执行链。
"""

import json
from pathlib import Path

QUERY_TYPES = ("KNOWN_FREE", "UNKNOWN", "OCCUPIED", "OUT_OF_MAP", "FRONTIER", "UNDEFINED")


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def query_class(row):
    """把实际查询结果归成 free/unknown/occupied/out_of_map。"""
    actual = str(row.get("actual_type") or "UNDEFINED")
    if actual == "KNOWN_FREE":
        return "free"
    if actual == "UNKNOWN":
        return "unknown"
    if actual == "OCCUPIED":
        return "occupied"
    if actual == "OUT_OF_MAP":
        return "out_of_map"
    return "unknown"


def is_inconsistent_snapshot(row):
    return bool(row.get("inconsistent_snapshot"))


def commits_by_version(planner_rows):
    return {
        int(row["trajectory_version"]): row
        for row in planner_rows
        if row.get("kind") == "trajectory_committed" and row.get("trajectory_version") is not None
    }


def command_attribution(command, commits):
    """命令只归属于实际提交过且仍覆盖该时刻的 trajectory_version。"""
    version = command.get("trajectory_version")
    commit = commits.get(int(version)) if version is not None else None
    if commit is None:
        return {
            "version": version,
            "plan_id": None,
            "status": "uncommitted_command",
            "commit": None,
        }
    start = float(commit.get("start_wall_time", command.get("stamp", 0.0)))
    end = start + float(commit.get("duration_s", 0.0))
    stamp = float(command.get("stamp", 0.0))
    active = [
        candidate
        for candidate in commits.values()
        if float(candidate.get("start_wall_time", 0.0)) <= stamp
    ]
    latest_start = (
        max(float(candidate.get("start_wall_time", 0.0)) for candidate in active)
        if active
        else None
    )
    # 控制 tick 可能在新轨迹提交后的一小段时间内仍发布旧指令；只有明显
    # 晚于替换点的旧版本才判为未执行。
    superseded = latest_start is not None and latest_start > start + 0.2
    if stamp < start or stamp > end or superseded:
        return {
            "version": version,
            "plan_id": None,
            "status": "expired_commit",
            "commit": commit,
        }
    return {
        "version": version,
        "plan_id": commit.get("plan_id"),
        "status": "active_commit",
        "commit": commit,
    }


def nearby_rows(rows, position, radius):
    selected = []
    for row in rows:
        point = row.get("position")
        if not isinstance(point, list) or len(point) != 3:
            continue
        if all(abs(float(point[index]) - float(position[index])) <= radius for index in range(3)):
            selected.append(row)
    return selected


def load_case(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
