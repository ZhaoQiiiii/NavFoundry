#!/usr/bin/env python3
"""场景冻结计划：生成、摘要与校验（仅标准库）。

plan.json 记录逻辑组、每组预期记录数、输入文件版本和计划摘要。
调度器以该文件为唯一计划来源；重试复用同一份计划。
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

SCHEMA = "zero-foundry/scene-plan-v1"
GROUP_RE = re.compile(r"^Group\s+(\d+)\b")
INPUT_FILES = (
    "labels.json",
    "output/3dgs.pcd",
    "output/3dgs.occ",
    "output/3dgs_inflated.occ",
    "output/3dgs.ply",
)


def parse_groups(tasks_file):
    """解析 all_tasks.txt：Group 行分界，首个非注释数据行是起点，其余是目标点。"""
    groups = []
    current = None
    for line in Path(tasks_file).read_text(encoding="utf-8").splitlines():
        match = GROUP_RE.match(line)
        if match:
            if current is not None:
                groups.append(current)
            current = {"group_id": match.group(1), "data_lines": 0}
            continue
        if current is None:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        current["data_lines"] += 1
    if current is not None:
        groups.append(current)
    for group in groups:
        group["targets_in_group"] = max(0, group.pop("data_lines") - 1)
    return groups


def expected_samples(groups, discrete, executions):
    if discrete:
        return [group["targets_in_group"] * executions for group in groups]
    return [executions for _ in groups]


def plan_summary(tasks_dir):
    digest = hashlib.sha256()
    for name in sorted(("all_tasks.txt", "prompts.txt", "offset.txt")):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        path = Path(tasks_dir, name)
        if path.is_file():
            digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def file_digest(path):
    path = Path(path)
    if not path.is_file():
        return {"missing": True}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest()}


def build(tasks_dir, plan_out, scene_dir, scene_key, target_type, yaw_mode,
          discrete, executions, targets_num, groups_requested):
    groups = parse_groups(Path(tasks_dir) / "all_tasks.txt")
    expected = expected_samples(groups, discrete=discrete, executions=executions)
    plan = {
        "schema": SCHEMA,
        "scene_key": scene_key,
        "scene_name": Path(scene_dir).name,
        "dataset_name": Path(scene_dir).parent.name,
        "target_type": target_type,
        "yaw_mode": yaw_mode,
        "discrete": bool(discrete),
        "executions_num": executions,
        "targets_num": targets_num,
        "groups_requested": groups_requested,
        "quota_shortfall": max(0, groups_requested - len(groups)),
        "groups": [
            {
                "group_id": group["group_id"],
                "targets_in_group": group["targets_in_group"],
                "expected_samples": samples,
            }
            for group, samples in zip(groups, expected)
        ],
        "plan_sha256": plan_summary(tasks_dir),
        "inputs": {
            rel: file_digest(Path(scene_dir, rel)) for rel in INPUT_FILES
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out = Path(plan_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return plan


def validate(plan_file, tasks_dir):
    errors = []
    try:
        plan = json.loads(Path(plan_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"cannot read plan: {exc}"]
    if plan.get("schema") != SCHEMA:
        errors.append(f"schema mismatch: {plan.get('schema')!r}")
    groups = parse_groups(Path(tasks_dir) / "all_tasks.txt")
    expected = expected_samples(
        groups, discrete=bool(plan.get("discrete")), executions=int(plan.get("executions_num", 0))
    )
    planned = plan.get("groups") or []
    if [g["group_id"] for g in planned] != [g["group_id"] for g in groups]:
        errors.append("group ids do not match all_tasks.txt")
    if [g.get("targets_in_group") for g in planned] != [g["targets_in_group"] for g in groups]:
        errors.append("target counts do not match all_tasks.txt")
    if [g.get("expected_samples") for g in planned] != expected:
        errors.append("expected sample counts do not match all_tasks.txt")
    digest = plan_summary(tasks_dir)
    if plan.get("plan_sha256") != digest:
        errors.append("plan_sha256 mismatch")
    return errors


def main():
    parser = argparse.ArgumentParser(description="批量采集场景计划")
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--tasks-dir", required=True)
    build_parser.add_argument("--plan-out", required=True)
    build_parser.add_argument("--scene-dir", required=True)
    build_parser.add_argument("--scene-key", required=True)
    build_parser.add_argument("--target-type", required=True)
    build_parser.add_argument("--yaw-mode", required=True)
    build_parser.add_argument("--discrete", type=int, choices=(0, 1), required=True)
    build_parser.add_argument("--executions", type=int, required=True)
    build_parser.add_argument("--targets-num", type=int, default=0)
    build_parser.add_argument("--groups-requested", type=int, required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--plan-file", required=True)
    validate_parser.add_argument("--tasks-dir", required=True)
    args = parser.parse_args()

    if args.command == "build":
        build(
            tasks_dir=args.tasks_dir,
            plan_out=args.plan_out,
            scene_dir=args.scene_dir,
            scene_key=args.scene_key,
            target_type=args.target_type,
            yaw_mode=args.yaw_mode,
            discrete=bool(args.discrete),
            executions=args.executions,
            targets_num=args.targets_num,
            groups_requested=args.groups_requested,
        )
        return 0
    errors = validate(args.plan_file, args.tasks_dir)
    for error in errors:
        print(f"计划校验失败: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
