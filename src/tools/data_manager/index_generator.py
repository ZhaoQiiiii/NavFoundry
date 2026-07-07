#!/usr/bin/env python3

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=Path, required=True)
    parser.add_argument("--max_group", type=int, required=True, help="最大任务组数量")
    parser.add_argument("--max_execution", type=int, required=True, help="最大执行次数")
    args = parser.parse_args()

    scene_dir = args.scene_dir
    scene_plans_dir = os.path.join(scene_dir, "scene_plans")
    parent_dir = os.path.dirname(os.path.abspath(scene_dir))

    #
    # 1. Extract Prompts
    #

    # 优先用富化后的 enriched_prompts.txt(整句中文, 原样保留);
    # 不存在则回退到原始 prompts.txt(可能含需翻译的中文方位词)。
    enriched_file = os.path.join(scene_plans_dir, "enriched_prompts.txt")
    prompts_file = os.path.join(scene_plans_dir, "prompts.txt")
    if os.path.exists(enriched_file):
        prompts_file = enriched_file
        is_enriched = True
        print(f"使用富化提示词: {enriched_file}")
    elif os.path.exists(prompts_file):
        is_enriched = False
        print(f"使用原始提示词: {prompts_file}")
    else:
        print(f"错误: 找不到 {enriched_file} 或 {prompts_file}")
        exit(1)

    prompts_data = []
    with open(prompts_file, "r", encoding="utf-8") as f:
        content = f.read()

    translation_map = {
        "前往": "Move to the",
        "左后方": "rear-left",
        "右后方": "rear-right",
        "左前方": "front-left",
        "右前方": "front-right",
        "左方": "left",
        "右方": "right",
        "前方": "front",
        "后方": "rear",
    }

    blocks = re.findall(r"Group \d+\n((?:(?!Group).*\n?)*)", content)
    for block in blocks:
        raw_instructions = [
            line.strip() for line in block.strip().split("\n") if line.strip()
        ]
        clean_and_translated = []
        for inst in raw_instructions:
            # 去除 #ID
            inst = re.sub(r"\s*#\d+", "", inst)

            # 原始 prompts 才做中文方位词翻译; 富化指令是整句中文, 原样保留
            if not is_enriched and re.search(r"[一-龥]", inst):
                for ch, en in translation_map.items():
                    if ch in inst:
                        inst = inst.replace(ch, en + " ")
                inst = re.sub(r"\s+", " ", inst).strip()
            clean_and_translated.append(inst)
        prompts_data.append(clean_and_translated)

    #
    # 2. Extract Start Point form Task Description
    #

    tasks_file = os.path.join(scene_plans_dir, "all_tasks.txt")
    if not os.path.exists(tasks_file):
        print(f"错误: 找不到文件 {tasks_file}")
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
    scenes = [
        d
        for d in os.listdir(scene_dir)
        if d.isdigit() and 1 <= int(d) <= args.max_group
    ]

    # 遍历 Group 文件夹
    for scene in sorted(scenes, key=int):
        scene_path = os.path.join(scene_dir, scene)

        # 遍历 Execution 文件夹
        groups = [
            d
            for d in os.listdir(scene_path)
            if d.isdigit() and 1 <= int(d) <= args.max_execution
        ]
        for group in sorted(groups, key=int):
            group_path = os.path.join(scene_path, group)

            # 遍历 Target 文件夹
            sub_tasks = [
                d
                for d in os.listdir(group_path)
                if os.path.isdir(os.path.join(group_path, d))
            ]
            for sub_task in sorted(sub_tasks):
                task_dir = os.path.join(group_path, sub_task)
                key = f"{scene}/{group}/{sub_task}"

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
        scene_idx = i + 1
        scene_str = str(scene_idx)

        if scene_idx not in start_points_map:
            continue

        initial_pose = start_points_map[scene_idx]
        current_scene_keys = [
            k for k in target_csv_map.keys() if k.startswith(f"{scene_str}/")
        ]
        all_execs = sorted(list(set(int(k.split("/")[1]) for k in current_scene_keys)))

        for exec_idx in all_execs:
            exec_str = str(exec_idx)
            last_pose = initial_pose

            key_prefix = f"{scene_str}/{exec_str}/"
            matched_keys = sorted(
                [k for k in target_csv_map.keys() if k.startswith(key_prefix)]
            )

            for key in matched_keys:
                csv_path = target_csv_map[key]
                df = pd.read_csv(csv_path, sep=r"\s+|,", engine="python", header=None)
                df[df.columns[0]] = pd.to_numeric(df.iloc[:, 0], errors="coerce")
                df = df.dropna(subset=[df.columns[0]])

                if not df.empty:
                    max_row = df[df.iloc[:, 0] == df.iloc[:, 0].max()].iloc[-1]
                    current_vals = max_row.iloc[2:].values.astype(float)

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
                    targets_AbsPose_map[key] = " ".join(
                        [f"{v:.4f}" for v in current_vals]
                    )
                    targets_RelPose_map[key] = " ".join([f"{v:.4f}" for v in rel_array])
                    last_pose = current_vals

    #
    # 5. Generata Instruction JSON
    #

    json_data = {}
    json_save_path = os.path.join(scene_dir, "training_index.json")

    # 遍历 Group
    for i, current_group_prompts in enumerate(prompts_data):
        scene_idx = i + 1
        scene_key = f"Group {scene_idx}"
        scene_str = str(scene_idx)
        json_data[scene_key] = {}

        current_scene_keys = [
            k for k in images_path_map.keys() if k.startswith(f"{scene_str}/")
        ]
        executions = sorted(list(set(int(k.split("/")[1]) for k in current_scene_keys)))

        # 遍历 Execution
        for exec_idx in executions:
            exec_key = f"Execution {exec_idx}"
            exec_str = str(exec_idx)
            json_data[scene_key][exec_key] = {}

            # 1. 写入 Start
            start_pose_str = ""
            if scene_idx in start_points_map:
                start_pose_array = start_points_map[scene_idx]
                start_pose_str = " ".join([f"{v:.4f}" for v in start_pose_array])
            json_data[scene_key][exec_key]["Start"] = {"AbsPose": start_pose_str}

            # 2. 写入 Targets
            key_prefix = f"{scene_str}/{exec_str}/"
            matched_keys = sorted(
                [k for k in images_path_map.keys() if k.startswith(key_prefix)]
            )

            for j, key in enumerate(matched_keys):
                target_key = f"Target {j + 1}"
                if j < len(current_group_prompts):
                    abs_pose = targets_AbsPose_map.get(key, "")
                    rel_pose = targets_RelPose_map.get(key, "")
                    json_data[scene_key][exec_key][target_key] = {
                        "AbsPose": abs_pose,
                        "RelPose": rel_pose,
                        "Prompt": current_group_prompts[j],
                        "ImagePath": images_path_map[key],
                    }

    with open(json_save_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=4, ensure_ascii=False)
    print(f"训练索引文件已生成: {json_save_path}")


if __name__ == "__main__":
    main()
