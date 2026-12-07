#!/usr/bin/env python3

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def parse_target_pose(csv_path):
    """取 target_points.csv 中编号最大、且最后出现的一行的位姿。"""
    rows = []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = [part for part in re.split(r"[,\s]+", line.strip()) if part]
            if len(parts) < 9:
                continue
            try:
                index = float(parts[0])
                values = np.array([float(part) for part in parts[2:9]])
            except ValueError:
                continue
            rows.append((index, values))
    if not rows:
        return None
    max_index = max(row[0] for row in rows)
    return [row for row in rows if row[0] == max_index][-1][1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=Path, required=True)
    args = parser.parse_args()

    scene_dir = args.scene_dir
    scene_plans_dir = os.path.join(scene_dir, "scene_plans")
    parent_dir = os.path.dirname(os.path.abspath(scene_dir))

    #
    # 1. Extract Prompts
    #

    prompts_file = os.path.join(scene_plans_dir, "prompts.txt")

    if not os.path.exists(prompts_file):
        print(f"[Index Generator] 错误: 找不到 {prompts_file}")
        exit(1)
    print(f"[Index Generator] 使用原始提示词: {prompts_file}")

    prompts_data = []
    with open(prompts_file, "r", encoding="utf-8") as f:
        content = f.read()

    # 解析分组并清理指令
    blocks = re.findall(r"Group \d+\n((?:(?!Group).*\n?)*)", content)
    for block in blocks:
        raw_instructions = [line.strip() for line in block.strip().split("\n") if line.strip()]
        clean_instructions = []
        for inst in raw_instructions:
            inst = re.sub(r"\s*#\d+", "", inst)  # 去除 #ID
            inst = re.sub(r"\s+", " ", inst).strip()  # 统一空白
            clean_instructions.append(inst)
        prompts_data.append(clean_instructions)

    #
    # 2. Extract Start Point form Task Description
    #

    tasks_file = os.path.join(scene_plans_dir, "all_tasks.txt")
    if not os.path.exists(tasks_file):
        print(f"[Index Generator] 错误: 找不到文件 {tasks_file}")
        exit(1)

    start_points_map = {}
    scene_counter = 1

    with open(tasks_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    i = 0
    while i < len(lines):
        if lines[i].startswith("Group "):
            if i + 1 < len(lines):
                data_parts = lines[i + 1].split()
                if len(data_parts) >= 3:
                    pos = np.array(data_parts[:3]).astype(float)
                    yaw = float(data_parts[-1]) if len(data_parts) >= 7 else 0.0
                    quat = Rotation.from_euler("z", yaw).as_quat()
                    start_points_map[scene_counter] = np.concatenate([pos, quat])
                    scene_counter += 1
            i += 1
            while i < len(lines):
                if lines[i].startswith("Group "):
                    break
                i += 1
        else:
            i += 1

    #
    # 3. Extract Targets Point & Images Path
    #

    target_csv_map = {}
    images_path_map = {}
    groups = [d for d in os.listdir(scene_dir) if d.isdigit() and 1 <= int(d)]

    # 遍历 Group 文件夹
    for group in sorted(groups, key=int):
        group_path = os.path.join(scene_dir, group)

        # 遍历 Target 文件夹
        targets = [
            d for d in os.listdir(group_path) if os.path.isdir(os.path.join(group_path, d)) and d.isdigit()
        ]
        for target in sorted(targets, key=int):
            task_dir = os.path.join(group_path, target)
            key = f"{group}/{target}"

            # target_points.csv
            target_csv = os.path.join(task_dir, "target_points.csv")
            if os.path.exists(target_csv):
                target_csv_map[key] = target_csv

            # images path
            images_dir = os.path.join(task_dir, "images")
            if os.path.isdir(images_dir):
                images_path_map[key] = os.path.relpath(images_dir, parent_dir)

    #
    # 4. Process Targets CSV (Get Abs & Rel Coord)
    #

    targets_AbsPose_map = {}
    targets_RelPose_map = {}

    for i, _ in enumerate(prompts_data):
        group_idx = i + 1
        group_str = str(group_idx)

        if group_idx not in start_points_map:
            continue

        last_pose = start_points_map[group_idx]
        matched_keys = sorted(
            [k for k in target_csv_map.keys() if k.startswith(f"{group_str}/")],
            key=lambda key: int(key.split("/")[1]),
        )

        for key in matched_keys:
            current_vals = parse_target_pose(target_csv_map[key])
            if current_vals is None:
                continue

            # 1. 计算位移差 (Translation Delta)
            pos_relative = current_vals[:3] - last_pose[:3]

            # 2. 计算旋转差 (Rotation Delta)
            r_last = Rotation.from_quat(last_pose[3:])
            r_current = Rotation.from_quat(current_vals[3:])
            r_relative = r_current * r_last.inv()
            quat_relative = r_relative.as_quat()
            if quat_relative[3] < 0:
                quat_relative *= -1

            rel_array = np.concatenate([pos_relative, quat_relative])
            targets_AbsPose_map[key] = " ".join([f"{v:.4f}" for v in current_vals])
            targets_RelPose_map[key] = " ".join([f"{v:.4f}" for v in rel_array])
            last_pose = current_vals

    #
    # 5. Generate Instruction JSON
    #

    json_data = {}
    json_save_path = os.path.join(scene_dir, "training_index.json")

    # 遍历 Group
    for i, current_group_prompts in enumerate(prompts_data):
        group_idx = i + 1
        group_key = f"Group {group_idx}"
        group_str = str(group_idx)
        json_data[group_key] = {}

        # 1. 写入 Start
        start_pose_str = ""
        if group_idx in start_points_map:
            start_pose_array = start_points_map[group_idx]
            start_pose_str = " ".join([f"{v:.4f}" for v in start_pose_array])
        json_data[group_key]["Start"] = {"AbsPose": start_pose_str}

        # 2. 写入 Targets
        matched_keys = sorted(
            [k for k in images_path_map.keys() if k.startswith(f"{group_str}/")],
            key=lambda key: int(key.split("/")[1]),
        )

        for j, key in enumerate(matched_keys):
            target_key = f"Target {j + 1}"
            if j < len(current_group_prompts):
                abs_pose = targets_AbsPose_map.get(key, "")
                rel_pose = targets_RelPose_map.get(key, "")
                json_data[group_key][target_key] = {
                    "AbsPose": abs_pose,
                    "RelPose": rel_pose,
                    "Prompt": current_group_prompts[j],
                    "ImagePath": images_path_map[key],
                }

    with open(json_save_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=4, ensure_ascii=False)
    print(f"[Index Generator] 训练索引文件已生成: {json_save_path}")


if __name__ == "__main__":
    main()
