#!/usr/bin/env python3
"""Read and write per-scene collection state in <scene>/states.json."""

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from sample_layout import (
    SceneLayoutError,
    is_formal_flat_name,
    list_scene_samples,
)
from sample_summary import SEQUENCE_SCHEMA

SCHEMA = "zero-foundry/scene-state-v1"
STATE_NAME = "states.json"


def empty_state(scene_dir):
    scene_dir = Path(scene_dir)
    return {
        "schema": SCHEMA,
        "dataset": scene_dir.parent.name,
        "scene": scene_dir.name,
        "collections": {},
    }


def load_state(scene_dir):
    path = Path(scene_dir) / STATE_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty_state(scene_dir)
    if not isinstance(payload, dict):
        return empty_state(scene_dir)
    collections = payload.get("collections")
    if not isinstance(collections, dict):
        payload["collections"] = {}
    return payload


def collection(state, target_type):
    collections = state.setdefault("collections", {})
    entry = collections.get(target_type)
    if not isinstance(entry, dict):
        entry = {
            "status": "running",
            "exit_code": None,
            "target_groups_num": 0,
            "updated_at": None,
            "failed_targets": [],
        }
        collections[target_type] = entry
    if not isinstance(entry.get("failed_targets"), list):
        entry["failed_targets"] = []
    return entry


def write_state(scene_dir, state):
    scene_dir = Path(scene_dir)
    scene_dir.mkdir(parents=True, exist_ok=True)
    output = scene_dir / STATE_NAME
    tmp = scene_dir / (STATE_NAME + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, output)


def record_is_published(payload):
    exit_code = payload.get("exit_code") if isinstance(payload, dict) else None
    return (
        isinstance(payload, dict)
        and payload.get("schema") == SEQUENCE_SCHEMA
        and payload.get("status") == "ok"
        and not isinstance(exit_code, bool)
        and exit_code == 0
    )


def is_published(target_dir):
    try:
        payload = json.loads(
            (Path(target_dir) / "record.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return record_is_published(payload)


def _unit_quaternion(quat):
    values = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError("invalid_quaternion")
    return (values / norm).tolist()


def resume_info(scene_dir, target_type, targets_num):
    """返回第一个未完成组的续采信息；已全部完成时返回 None。"""
    del target_type  # 状态按 target_type 分开；续采只看该场景已发布样本
    try:
        import numpy as np
    except ImportError:
        return None
    groups = published_groups(scene_dir)
    for group_id in sorted(groups, key=int):
        rows = groups[group_id]
        published = [row for row in rows if row["published"]]
        if not published or len(published) >= int(targets_num):
            continue
        occupied = [row["target_index"] for row in rows]
        max_index = max(occupied, default=0)
        last = max(published, key=lambda row: row["target_index"])
        try:
            with np.load(last["directory"] / "trajectory.npz",
                         allow_pickle=False) as data:
                position = np.asarray(data["p"][-1], dtype=np.float64)
                quat = np.asarray(data["q"][-1], dtype=np.float64)
            meta = json.loads(
                (last["directory"] / "meta.json").read_text(encoding="utf-8"))
            world = np.asarray(meta["world_from_sequence"], dtype=np.float64)
        except (OSError, ValueError, KeyError, IndexError):
            continue
        if position.shape != (3,) or quat.shape != (4,):
            continue
        w, x, y, z = _unit_quaternion(quat)
        local_rotation = np.asarray([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
             2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
             2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w),
             1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        position = world[:3, :3] @ position + world[:3, 3]
        rotation = world[:3, :3] @ local_rotation
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        return {
            "group_id": group_id,
            "existing": len(published),
            "remaining": int(targets_num) - len(published),
            "max_index": max_index,
            "start_x": float(position[0]),
            "start_y": float(position[1]),
            "start_z": float(position[2]),
            "start_yaw": yaw,
        }
    return None


def published_groups(scene_dir):
    groups = {}
    for row in list_scene_samples(scene_dir):
        groups.setdefault(row["group_id"], []).append(row)
    return groups


def scene_complete(scene_dir, target_type, targets_num, target_groups_num):
    """整个场景的所有目标组是否都已达到目标样本数。"""
    del target_type  # 状态按 target_type 分开；完成判定只看该场景已发布样本
    targets_num = int(targets_num)
    target_groups_num = int(target_groups_num)
    if targets_num <= 0 or target_groups_num <= 0:
        return False
    groups = published_groups(scene_dir)
    group_ids = sorted(groups, key=int)
    if len(group_ids) < target_groups_num:
        return False
    selected = group_ids[:target_groups_num]
    first = int(selected[0])
    if [int(group_id) for group_id in selected] != list(
            range(first, first + target_groups_num)):
        return False
    for group_id in selected:
        published = [row for row in groups[group_id] if row["published"]]
        if len(published) < targets_num:
            return False
    return True


def count_published(scene_dir, group_id=None):
    """Count published sequences, optionally restricted to one group."""
    return len(list_scene_samples(
        scene_dir, published_only=True, group_id=group_id))


def count_published_in_dir(directory):
    """Count published sequences in any directory tree (batch group work dirs)."""
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    count = 0
    for record_path in directory.rglob("record.json"):
        try:
            payload = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record_is_published(payload):
            count += 1
    return count


def has_published_sample(directory):
    directory = Path(directory)
    for record_path in directory.rglob("record.json"):
        try:
            payload = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record_is_published(payload):
            return True
    return False


def clean_empty_sequences(scene_dir):
    """删除没有任何已发布样本的 flat 序列目录，返回被删除的目录名。"""
    scene_dir = Path(scene_dir)
    try:
        entries = sorted(scene_dir.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return []
    removed = []
    for entry in entries:
        if not is_formal_flat_name(entry.name):
            continue
        if entry.is_symlink() or not entry.is_dir():
            continue
        if has_published_sample(entry):
            continue
        shutil.rmtree(entry, ignore_errors=True)
        removed.append(entry.name)
    return removed


def existing_targets(scene_dir, target_type, group_id):
    """返回该组已发布样本末帧的世界坐标，用于续采时避免重复采点。"""
    del target_type
    rows = []
    for row in list_scene_samples(
            scene_dir, published_only=True, group_id=group_id):
        try:
            meta = json.loads(
                (row["directory"] / "meta.json").read_text(encoding="utf-8"))
            with np.load(row["directory"] / "trajectory.npz",
                         allow_pickle=False) as trajectory:
                local = np.asarray(trajectory["p"][-1], dtype=np.float64)
            world = np.asarray(meta["world_from_sequence"], dtype=np.float64)
            position = world[:3, :3] @ local + world[:3, 3]
            rows.append({
                "target": {
                    "x": float(position[0]),
                    "y": float(position[1]),
                    "z": float(position[2]),
                },
                "radius_m": 1.0,
                "reason": "existing_sample",
            })
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
    return rows


def read_status(scene_dir, target_type):
    entry = load_state(scene_dir).get("collections", {}).get(target_type)
    if not isinstance(entry, dict):
        return "missing"
    return entry.get("status") or "missing"


def update_status(scene_dir, target_type, status, exit_code,
                  target_groups_num=None):
    state = load_state(scene_dir)
    entry = collection(state, target_type)
    entry["status"] = status
    entry["exit_code"] = int(exit_code)
    if target_groups_num is not None:
        entry["target_groups_num"] = int(target_groups_num)
    entry["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_state(scene_dir, state)
    return state


def append_failed_target(scene_dir, target_type, entry):
    state = load_state(scene_dir)
    record = collection(state, target_type)
    record["failed_targets"].append(entry)
    record["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_state(scene_dir, state)
    return state


def export_failed_targets(scene_dir, target_type):
    entry = load_state(scene_dir).get("collections", {}).get(target_type) or {}
    targets = entry.get("failed_targets") or []
    return [item for item in targets if isinstance(item, dict)]


def main(argv=None):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--scene-dir", type=Path, required=True)
    status_parser.add_argument("--target-type", required=True)

    update_parser = subparsers.add_parser("update")
    update_parser.add_argument("--scene-dir", type=Path, required=True)
    update_parser.add_argument("--target-type", required=True)
    update_parser.add_argument("--status", required=True)
    update_parser.add_argument("--exit-code", type=int, required=True)
    update_parser.add_argument("--target-groups-num", type=int, default=None)

    export_parser = subparsers.add_parser("export-failures")
    export_parser.add_argument("--scene-dir", type=Path, required=True)
    export_parser.add_argument("--target-type", required=True)

    resume_parser = subparsers.add_parser("resume-info")
    resume_parser.add_argument("--scene-dir", type=Path, required=True)
    resume_parser.add_argument("--target-type", required=True)
    resume_parser.add_argument("--targets-num", type=int, required=True)

    existing_parser = subparsers.add_parser("existing-targets")
    existing_parser.add_argument("--scene-dir", type=Path, required=True)
    existing_parser.add_argument("--target-type", required=True)
    existing_parser.add_argument("--group-id", required=True)

    complete_parser = subparsers.add_parser("scene-complete")
    complete_parser.add_argument("--scene-dir", type=Path, required=True)
    complete_parser.add_argument("--target-type", required=True)
    complete_parser.add_argument("--targets-num", type=int, required=True)
    complete_parser.add_argument(
        "--target-groups-num", type=int, required=True)

    clean_parser = subparsers.add_parser("clean-empty-sequences")
    clean_parser.add_argument("--scene-dir", type=Path, required=True)

    count_parser = subparsers.add_parser("count-published")
    count_parser.add_argument("--scene-dir", type=Path, required=True)
    count_parser.add_argument("--group-id", default=None)
    count_parser.add_argument("--target-type", default=None)

    count_dir_parser = subparsers.add_parser("count-published-dir")
    count_dir_parser.add_argument("--dir", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        return dispatch(args)
    except SceneLayoutError as error:
        print("layout_error: %s" % error, file=sys.stderr)
        return 2


def dispatch(args):
    if args.command == "status":
        print(read_status(args.scene_dir, args.target_type))
    elif args.command == "update":
        update_status(
            args.scene_dir, args.target_type, args.status,
            args.exit_code, args.target_groups_num)
    elif args.command == "export-failures":
        for entry in export_failed_targets(args.scene_dir, args.target_type):
            print(json.dumps(entry, ensure_ascii=False, sort_keys=True))
    elif args.command == "resume-info":
        info = resume_info(
            args.scene_dir, args.target_type, args.targets_num)
        if info is None:
            return 1
        print("RESUME_GROUP_ID=%s" % info["group_id"])
        print("RESUME_EXISTING_TARGETS=%s" % info["existing"])
        print("RESUME_REMAINING=%s" % info["remaining"])
        print("RESUME_MAX_INDEX=%s" % info["max_index"])
        for key in ("start_x", "start_y", "start_z", "start_yaw"):
            print("%s=%r" % ("RESUME_" + key.upper(), info[key]))
    elif args.command == "existing-targets":
        for entry in existing_targets(
                args.scene_dir, args.target_type, args.group_id):
            print(json.dumps(entry, ensure_ascii=False, sort_keys=True))
    elif args.command == "scene-complete":
        return 0 if scene_complete(
            args.scene_dir, args.target_type, args.targets_num,
            args.target_groups_num) else 1
    elif args.command == "clean-empty-sequences":
        for name in clean_empty_sequences(args.scene_dir):
            print(name)
    elif args.command == "count-published":
        print(count_published(args.scene_dir, args.group_id))
    elif args.command == "count-published-dir":
        print(count_published_in_dir(args.dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
