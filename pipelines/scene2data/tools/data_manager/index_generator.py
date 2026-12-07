#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class IndexGenerationError(RuntimeError):
    pass


def load_goal_events(task_dir):
    path = Path(task_dir) / "events.jsonl"
    if not path.is_file():
        raise IndexGenerationError("missing events.jsonl: %s" % path)
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except ValueError as exc:
            raise IndexGenerationError("invalid events.jsonl: %s" % exc) from exc
        if isinstance(value, dict):
            events.append(value)
    return events


def parse_goal_pose(task_dir):
    """Return the effective goal pose as [x, y, z, qx, qy, qz, qw]."""
    events = load_goal_events(task_dir)
    goals = [
        event for event in events
        if event.get("event") == "goal"
        and isinstance(event.get("details"), dict)
    ]
    effective = [
        event for event in goals
        if event["details"].get("effective") is True
    ]
    if effective:
        chosen = effective[-1]
    else:
        with_position = [
            event for event in goals
            if event["details"].get("position") is not None
            or event["details"].get("waypoints")
        ]
        if not with_position:
            raise IndexGenerationError("missing goal event: %s" % task_dir)
        chosen = with_position[-1]

    details = chosen["details"]
    position = details.get("position")
    if position is None and details.get("waypoints"):
        position = details["waypoints"][-1]
    if position is None:
        raise IndexGenerationError("goal has no position: %s" % task_dir)
    position = np.asarray(position, dtype=np.float64)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise IndexGenerationError("invalid goal position: %s" % task_dir)

    orientation = details.get("orientation", [0.0, 0.0, 0.0, 1.0])
    order = details.get("orientation_order", "xyzw")
    orientation = np.asarray(orientation, dtype=np.float64)
    if orientation.shape != (4,) or not np.all(np.isfinite(orientation)):
        raise IndexGenerationError("invalid goal orientation: %s" % task_dir)
    if order == "wxyz":
        orientation = orientation[[1, 2, 3, 0]]
    elif order != "xyzw":
        raise IndexGenerationError("invalid orientation_order: %s" % task_dir)
    if float(np.linalg.norm(orientation)) <= 0.0:
        raise IndexGenerationError("zero goal orientation: %s" % task_dir)
    return np.concatenate([position, orientation])


def require_published(task_dir):
    path = Path(task_dir) / "saver_result.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IndexGenerationError("unpublished sample: %s" % task_dir) from exc
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        raise IndexGenerationError("unpublished sample: %s" % task_dir)


def load_start_pose(task_dir):
    state_path = Path(task_dir) / "state.npy"
    quat_path = Path(task_dir) / "quat.npy"
    try:
        state = np.load(state_path, mmap_mode="r", allow_pickle=False)
        quat = np.load(quat_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise IndexGenerationError("missing state/quat: %s" % task_dir) from exc
    if state.ndim != 2 or state.shape[1] != 12 or state.shape[0] < 1:
        raise IndexGenerationError("invalid state.npy: %s" % task_dir)
    if quat.ndim != 2 or quat.shape[1] != 4 or quat.shape[0] < 1:
        raise IndexGenerationError("invalid quat.npy: %s" % task_dir)
    position = np.asarray(state[0, 0:3], dtype=np.float64)
    w, x, y, z = [float(value) for value in quat[0]]
    orientation = np.asarray([x, y, z, w], dtype=np.float64)
    if not np.all(np.isfinite(position)) \
            or not np.all(np.isfinite(orientation)) \
            or float(np.linalg.norm(orientation)) <= 0.0:
        raise IndexGenerationError("invalid start pose: %s" % task_dir)
    return np.concatenate([position, orientation])


def pose_text(pose):
    return " ".join("%.4f" % float(value) for value in pose)


def relative_pose(current, previous):
    position = current[:3] - previous[:3]
    r_previous = Rotation.from_quat(previous[3:])
    r_current = Rotation.from_quat(current[3:])
    quat = (r_current * r_previous.inv()).as_quat()
    if quat[3] < 0:
        quat = -quat
    return np.concatenate([position, quat])


def numeric_dirs(path):
    return sorted(
        [entry for entry in Path(path).iterdir()
         if entry.is_dir() and entry.name.isdigit()],
        key=lambda entry: int(entry.name),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=Path, required=True)
    args = parser.parse_args()
    scene_dir = args.scene_dir
    parent_dir = os.path.dirname(os.path.abspath(scene_dir))

    json_data = {}
    try:
        for group_dir in numeric_dirs(scene_dir):
            targets = numeric_dirs(group_dir)
            if not targets:
                continue
            start_pose = load_start_pose(targets[0])
            group_key = "Group %s" % group_dir.name
            json_data[group_key] = {
                "Start": {"AbsPose": pose_text(start_pose)},
            }
            last_pose = start_pose
            for index, target_dir in enumerate(targets, start=1):
                require_published(target_dir)
                pose = parse_goal_pose(target_dir)
                entry = {
                    "AbsPose": pose_text(pose),
                    "RelPose": pose_text(relative_pose(pose, last_pose)),
                }
                rgb_path = target_dir / "rgb.npy"
                if rgb_path.is_file():
                    entry["ImagePath"] = os.path.relpath(
                        rgb_path, parent_dir)
                json_data[group_key]["Target %d" % index] = entry
                last_pose = pose
    except IndexGenerationError as exc:
        print("[Index Generator] 错误: %s" % exc)
        return 1

    json_save_path = os.path.join(scene_dir, "training_index.json")
    with open(json_save_path, "w", encoding="utf-8") as handle:
        json.dump(json_data, handle, indent=4, ensure_ascii=False)
    print("[Index Generator] 训练索引文件已生成: %s" % json_save_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
