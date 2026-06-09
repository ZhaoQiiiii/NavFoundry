#!/usr/bin/env python3

import argparse
import os
import shutil
from datetime import datetime


def count_folders_except_plans(directory):
    """统计目录中除scene_plans外的文件夹数量"""
    if not os.path.exists(directory):
        return 0, []
    all_items = os.listdir(directory)
    folders = [
        item
        for item in all_items
        if os.path.isdir(os.path.join(directory, item)) and item != "scene_plans"
    ]
    return len(folders), folders


def load_existing_scenes(scene_file):
    """从现有文件读取所有场景（去重）"""
    if not os.path.exists(scene_file):
        return []
    scenes = []
    with open(scene_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("="):
                scenes.append(line)
    return sorted(list(set(scenes)))


def save_scenes_to_file(scenes, scene_file, task_groups_num=10):
    """保存场景列表到文件"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(scene_file, "w", encoding="utf-8") as f:
        f.write("# 已完成采集的场景列表\n")
        f.write(f"# 更新时间: {timestamp}\n")
        f.write(f"# 场景数量: {len(scenes)}\n")
        f.write(f"# 任务组阈值: {task_groups_num}\n")
        f.write("# 注意: 此文件包含历史所有已采集场景记录\n")
        f.write("=" * 40 + "\n\n")
        for scene in scenes:
            f.write(f"{scene}\n")
    print(f"场景列表已更新: {scene_file}")
    print(f"总计记录场景: {len(scenes)} 个")


def scan_and_print_stats(args):
    """功能1: 打印采集情况"""
    base_dir = args.dir
    task_groups_num = args.threshold

    if not os.path.exists(base_dir):
        print(f"错误: 目录不存在 - {base_dir}")
        return

    print(f"扫描目录: {base_dir}")
    print("=" * 60)

    all_scenes = []
    finished_scenes = []
    unfinished_scenes = []

    scenes = sorted(
        [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    )

    for scene_name in scenes:
        scene_path = os.path.join(base_dir, scene_name)
        task_count, _ = count_folders_except_plans(scene_path)
        status = "✅" if task_count >= task_groups_num else ""
        print(f"{scene_name}: {task_count} 个任务组 {status}")

        all_scenes.append(scene_name)
        if task_count >= task_groups_num:
            finished_scenes.append(scene_name)
        else:
            unfinished_scenes.append(scene_name)

    print("=" * 60)
    print(
        f"总场景数: {len(all_scenes)} | 已完成: {len(finished_scenes)} | 未完成: {len(unfinished_scenes)}"
    )


def move_scenes(args):
    """功能2: 移动场景并更新文件"""
    base_dir = args.source
    dest_dir = args.dest
    scene_file = args.file
    task_groups_num = args.threshold

    print("=" * 60)
    print(f"源目录: {base_dir}\n目标目录: {dest_dir}\n记录文件: {scene_file}")

    if not os.path.exists(base_dir):
        print(f"错误: 源目录不存在 - {base_dir}")
        return

    os.makedirs(dest_dir, exist_ok=True)

    # 扫描
    new_scenes = []
    all_source_scenes = sorted(
        [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    )

    for scene_name in all_source_scenes:
        scene_path = os.path.join(base_dir, scene_name)
        task_count, _ = count_folders_except_plans(scene_path)
        if task_count >= task_groups_num:
            new_scenes.append(scene_name)

    if not new_scenes:
        print("\n源目录中没有新场景！")
        return

    # 移动
    moved_count = 0
    for scene_name in new_scenes:
        source_path = os.path.join(base_dir, scene_name)
        dest_path = os.path.join(dest_dir, scene_name)
        if os.path.exists(dest_path):
            print(f"跳过 {scene_name}: ❌ 目标已存在")
            continue
        try:
            shutil.move(source_path, dest_path)
            print(f"移动 {scene_name}: ✅")
            moved_count += 1
        except Exception as e:
            print(f"移动 {scene_name}: ❌ 错误: {e}")

    # 更新文件
    existing_scenes = load_existing_scenes(scene_file)
    all_scenes = sorted(list(set(existing_scenes + new_scenes)))
    save_scenes_to_file(all_scenes, scene_file, task_groups_num)


def update_only(args):
    """功能3: 只更新记录文件"""
    base_dir = args.source
    scene_file = args.file
    task_groups_num = args.threshold

    if not os.path.exists(base_dir):
        print(f"错误: 目录不存在 - {base_dir}")
        return

    new_scenes = []
    all_source_scenes = sorted(
        [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    )

    for scene_name in all_source_scenes:
        scene_path = os.path.join(base_dir, scene_name)
        task_count, _ = count_folders_except_plans(scene_path)
        if task_count >= task_groups_num:
            new_scenes.append(scene_name)

    existing_scenes = load_existing_scenes(scene_file)
    all_scenes = sorted(list(set(existing_scenes + new_scenes)))
    save_scenes_to_file(all_scenes, scene_file, task_groups_num)
    print("记录文件更新完成。")


def main():
    parser = argparse.ArgumentParser(description="导航数据管理工具")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # 默认阈值
    DEFAULT_THRESHOLD = 10
    DEFAULT_DIR = os.path.expanduser("")

    # Scan 命令
    scan_parser = subparsers.add_parser("scan", help="扫描并打印采集统计")
    scan_parser.add_argument("dir", nargs="?", default=DEFAULT_DIR, help="待扫描的目录")
    scan_parser.add_argument(
        "--threshold",
        "-t",
        type=int,
        default=DEFAULT_THRESHOLD,
        help="判定完成的任务组数量阈值",
    )

    # Move 命令
    move_parser = subparsers.add_parser("move", help="移动已完成场景并更新记录")
    move_parser.add_argument("source", help="源目录")
    move_parser.add_argument("dest", help="目标目录")
    move_parser.add_argument("file", help="记录文件路径 (.txt)")
    move_parser.add_argument(
        "--threshold", "-t", type=int, default=DEFAULT_THRESHOLD, help="阈值"
    )

    # Update 命令
    update_parser = subparsers.add_parser("update", help="仅扫描并更新记录文件")
    update_parser.add_argument("source", help="源目录")
    update_parser.add_argument("file", help="记录文件路径 (.txt)")
    update_parser.add_argument(
        "--threshold", "-t", type=int, default=DEFAULT_THRESHOLD, help="阈值"
    )

    args = parser.parse_args()

    # 逻辑分发
    if args.command == "scan" or args.command is None:
        if args.command is None:
            args.dir = DEFAULT_DIR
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
