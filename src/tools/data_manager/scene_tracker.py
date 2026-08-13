#!/usr/bin/env python3

import argparse
import os
import shutil
from datetime import datetime


def load_existing_scenes(scene_file, target_type=None):
    """读取已完成场景记录，返回 {scene_name: {type1, type2, ...}}

    格式: scene_name|[type1, type2, ...]
    若指定 target_type，则仅返回包含该类型的场景名集合。
    """
    if not os.path.exists(scene_file):
        return {}
    scenes = {}
    with open(scene_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("="):
                continue
            if "|" in line:
                name, types_str = line.split("|", 1)
                name = name.strip()
                # 解析 [type1, type2, ...]
                types_str = types_str.strip().strip("[]")
                types_set = {t.strip() for t in types_str.split(",") if t.strip()} if types_str else set()
                if types_set:
                    scenes[name] = types_set

    if target_type is not None:
        return {name for name, types_set in scenes.items() if target_type in types_set}
    return scenes


def save_scenes_to_file(scenes_dict, scene_file, task_groups_num=10, dataset_name=""):
    """保存场景字典到文件，格式：scene_name|[type1, type2, ...]"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_scenes = len(scenes_dict)
    with open(scene_file, "w", encoding="utf-8") as f:
        f.write(f"# 数据集名称: {dataset_name}\n")
        f.write(f"# 已采集场景数量: {total_scenes}\n")
        f.write(f"# 目标任务组数量: {task_groups_num}\n")
        f.write(f"# 更新时间: {timestamp}\n")
        f.write("=" * 40 + "\n\n")
        for scene_name in sorted(scenes_dict.keys()):
            types_list = ", ".join(sorted(scenes_dict[scene_name]))
            f.write(f"{scene_name}|[{types_list}]\n")
    print(f"[Scene Tracker] 场景列表已更新: {scene_file}")
    print(f"[Scene Tracker] 总计记录场景: {total_scenes} 个")


def count_task_groups(scene_path, target_type):
    """scene_path/target_type/ 下排除 scene_plans 的编号目录数"""
    d = os.path.join(scene_path, target_type)
    if not os.path.exists(d):
        return 0
    return sum(1 for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)) and x != "scene_plans")


def scan_and_print_stats(args):
    """扫描并打印采集情况"""
    base_dir = args.dir
    threshold = args.threshold
    target_type = args.target_type

    if not os.path.exists(base_dir):
        print(f"[Scene Tracker] 错误: 目录不存在 - {base_dir}")
        return

    print(f"[Scene Tracker] 扫描目录: {base_dir}")
    print(f"[Scene Tracker] 目标点类型: {target_type}")
    print("[Scene Tracker] " + "=" * 60)

    finished = []
    unfinished = []

    scenes = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    for scene_name in scenes:
        n = count_task_groups(os.path.join(base_dir, scene_name), target_type)
        status = "✅" if n >= threshold else ""
        print(f"[Scene Tracker]   {scene_name}: {n} 个任务组 {status}")
        (finished if n >= threshold else unfinished).append(scene_name)

    print("[Scene Tracker] " + "=" * 60)
    print(f"[Scene Tracker] 总场景数: {len(scenes)} | 已完成: {len(finished)} | 未完成: {len(unfinished)}")


def move_scenes(args):
    # 移动已完成场景并更新文件

    base_dir = args.source
    dest_dir = args.dest
    scene_file = args.file
    threshold = args.threshold
    target_type = args.target_type

    if not os.path.exists(base_dir):
        print(f"[Scene Tracker] 错误: 源目录不存在 - {base_dir}")
        return

    os.makedirs(dest_dir, exist_ok=True)

    new_scenes = []
    all_source_scenes = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    for scene_name in all_source_scenes:
        n = count_task_groups(os.path.join(base_dir, scene_name), target_type)
        if n >= threshold:
            new_scenes.append(scene_name)

    if not new_scenes:
        print("\n[Scene Tracker] 源目录中没有新场景！")
        return

    moved_count = 0
    for scene_name in new_scenes:
        source_path = os.path.join(base_dir, scene_name)
        dest_path = os.path.join(dest_dir, scene_name)
        if os.path.exists(dest_path):
            print(f"[Scene Tracker] 跳过 {scene_name}: ❌ 目标已存在")
            continue
        try:
            shutil.move(source_path, dest_path)
            print(f"[Scene Tracker] 移动 {scene_name}: ✅")
            moved_count += 1
        except Exception as e:
            print(f"[Scene Tracker] 移动 {scene_name}: ❌ 错误: {e}")

    print(f"[Scene Tracker] 移动完成: {moved_count} 个场景")
    existing = load_existing_scenes(scene_file)
    for scene_name in new_scenes:
        if scene_name not in existing:
            existing[scene_name] = set()
        existing[scene_name].add(target_type)
    save_scenes_to_file(existing, scene_file, threshold, dataset_name=args.dataset_name)


def update_only(args):
    """只更新记录文件"""
    base_dir = args.source
    scene_file = args.file
    threshold = args.threshold
    target_type = args.target_type

    if not os.path.exists(base_dir):
        print(f"[Scene Tracker] 错误: 目录不存在 - {base_dir}")
        return

    new_scenes = []
    all_source_scenes = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    for scene_name in all_source_scenes:
        n = count_task_groups(os.path.join(base_dir, scene_name), target_type)
        if n >= threshold:
            new_scenes.append(scene_name)

    existing = load_existing_scenes(scene_file)
    for scene_name in new_scenes:
        if scene_name not in existing:
            existing[scene_name] = set()
        existing[scene_name].add(target_type)
    save_scenes_to_file(existing, scene_file, threshold, dataset_name=args.dataset_name)
    print("[Scene Tracker] 记录文件更新完成。")


def main():
    parser = argparse.ArgumentParser(description="场景数据跟踪管理工具")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    DEFAULT_THRESHOLD = 10

    # scan
    p = subparsers.add_parser("scan", help="扫描并打印采集统计")
    p.add_argument("--dir", default="", help="待扫描的目录")
    p.add_argument("--threshold", "-t", type=int, default=DEFAULT_THRESHOLD, help="任务组数量阈值")
    p.add_argument("--target-type", required=True, help="目标点类型（如 navigation）")

    # move
    p = subparsers.add_parser("move", help="移动已完成场景并更新记录")
    p.add_argument("--source", required=True, help="源目录")
    p.add_argument("--dest", required=True, help="目标目录")
    p.add_argument("--file", required=True, help="记录文件路径 (.txt)")
    p.add_argument("--threshold", "-t", type=int, required=True, help="任务组数量阈值")
    p.add_argument("--target-type", required=True, help="目标点类型（如 navigation）")
    p.add_argument("--dataset-name", required=True, help="数据集名称")

    # update
    p = subparsers.add_parser("update", help="仅扫描并更新记录文件")
    p.add_argument("--source", required=True, help="源目录")
    p.add_argument("--file", required=True, help="记录文件路径 (.txt)")
    p.add_argument("--threshold", "-t", type=int, default=DEFAULT_THRESHOLD, help="任务组数量阈值")
    p.add_argument("--target-type", required=True, help="目标点类型（如 navigation）")
    p.add_argument("--dataset-name", required=True, help="数据集名称")

    args = parser.parse_args()

    if args.command == "scan" or args.command is None:
        if args.command is None:
            args.dir = ""
            args.threshold = DEFAULT_THRESHOLD
        scan_and_print_stats(args)
    elif args.command == "move":
        move_scenes(args)
    elif args.command == "update":
        update_only(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
