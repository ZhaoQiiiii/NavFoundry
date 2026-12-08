#!/usr/bin/env python3

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

TOOLS_ROOT = Path(__file__).resolve().parents[1]
DATA_COLLECTION = TOOLS_ROOT / "data_collection"
if str(DATA_COLLECTION) not in sys.path:
    sys.path.insert(0, str(DATA_COLLECTION))

from sample_summary import SAMPLE_SCHEMA, summarize_sample  # noqa: E402


class IndexGenerationError(RuntimeError):
    pass


def _read_json(path, name):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IndexGenerationError(
            "missing or invalid %s: %s" % (name, path)) from exc
    if not isinstance(payload, dict):
        raise IndexGenerationError("invalid %s: %s" % (name, path))
    return payload


def load_goal(task_dir):
    """Return the final goal position and wxyz quaternion."""
    task_dir = Path(task_dir)
    payload = _read_json(task_dir / "goal.json", "goal.json")
    if payload.get("frame") != "world":
        raise IndexGenerationError("invalid goal frame: %s" % task_dir)
    try:
        position = np.asarray(payload.get("position"), dtype=np.float64)
        orientation = np.asarray(payload.get("orientation"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise IndexGenerationError("invalid goal pose: %s" % task_dir) from exc
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise IndexGenerationError("invalid goal position: %s" % task_dir)
    if orientation.shape != (4,) or not np.all(np.isfinite(orientation)):
        raise IndexGenerationError("invalid goal orientation: %s" % task_dir)
    if float(np.linalg.norm(orientation)) <= 0.0:
        raise IndexGenerationError("zero goal orientation: %s" % task_dir)
    return position, orientation


def orientation_order(task_dir):
    payload = _read_json(Path(task_dir) / "meta.json", "meta.json")
    order = payload.get("orientation_order")
    if order != "wxyz":
        raise IndexGenerationError(
            "invalid orientation_order: %s" % task_dir)
    return order


def parse_goal_pose(task_dir):
    """Return the final goal pose as [x, y, z, qx, qy, qz, qw]."""
    position, orientation = load_goal(task_dir)
    if orientation_order(task_dir) == "wxyz":
        orientation = orientation[[1, 2, 3, 0]]
    return np.concatenate([position, orientation])


def _count(payload, key):
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def require_published(task_dir):
    task_dir = Path(task_dir)
    try:
        payload = json.loads(
            (task_dir / "record.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IndexGenerationError(
            "unpublished sample: %s" % task_dir) from exc
    if (not isinstance(payload, dict)
            or payload.get("schema") != SAMPLE_SCHEMA
            or payload.get("status") != "ok"
            or _count(payload, "exit_code") != 0):
        raise IndexGenerationError("unpublished sample: %s" % task_dir)
    summary = summarize_sample(task_dir)
    if not summary["valid"]:
        raise IndexGenerationError(
            "unpublished sample: %s: %s"
            % (task_dir, "; ".join(summary["errors"])))
    if (_count(payload, "frames") != summary["frames"]
            or _count(payload, "rgb_frames") != summary["rgb_frames"]
            or _count(payload, "depth_frames") != summary["depth_frames"]):
        raise IndexGenerationError("unpublished sample: %s" % task_dir)


def load_start_pose(task_dir):
    task_dir = Path(task_dir)
    try:
        with np.load(task_dir / "trajectory.npz", allow_pickle=False) as data:
            position = np.asarray(data["p"][0], dtype=np.float64)
            quat = np.asarray(data["q"][0], dtype=np.float64)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        raise IndexGenerationError(
            "missing trajectory.npz: %s" % task_dir) from exc
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise IndexGenerationError("invalid start position: %s" % task_dir)
    if quat.shape != (4,) or not np.all(np.isfinite(quat)):
        raise IndexGenerationError(
            "invalid start orientation: %s" % task_dir)
    if float(np.linalg.norm(quat)) <= 0.0:
        raise IndexGenerationError("zero start orientation: %s" % task_dir)
    if orientation_order(task_dir) == "wxyz":
        quat = quat[[1, 2, 3, 0]]
    return np.concatenate([position, quat])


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
