#!/usr/bin/env python3

import argparse
import os
import sys
from pathlib import Path

TOOLS_ROOT = Path(__file__).resolve().parents[1]
DATA_COLLECTION = TOOLS_ROOT / "data_collection"
if str(DATA_COLLECTION) not in sys.path:
    sys.path.insert(0, str(DATA_COLLECTION))

from sample_layout import list_scene_samples  # noqa: E402


def count_task_groups(scene_path):
    """统计场景记录中的唯一逻辑 group_id。"""
    rows = list_scene_samples(scene_path)
    return len({row["group_id"] for row in rows if row["record"] is not None})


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

    scenes = sorted(
        [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    )
    for scene_name in scenes:
        try:
            n = count_task_groups(os.path.join(base_dir, scene_name))
        except ValueError as error:
            print("[Scene Tracker] 错误: %s: %s" % (scene_name, error),
                  file=sys.stderr)
            unfinished.append(scene_name)
            continue
        status = "✅" if n >= threshold else ""
        print(f"[Scene Tracker]   {scene_name}: {n} 个任务组 {status}")
        (finished if n >= threshold else unfinished).append(scene_name)

    print("[Scene Tracker] " + "=" * 60)
    print(f"[Scene Tracker] 总场景数: {len(scenes)} | 已完成: {len(finished)} | 未完成: {len(unfinished)}")


def main():
    parser = argparse.ArgumentParser(description="场景数据跟踪管理工具")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    DEFAULT_THRESHOLD = 10

    p = subparsers.add_parser("scan", help="扫描并打印采集统计")
    p.add_argument("--dir", default="", help="待扫描的目录")
    p.add_argument("--threshold", "-t", type=int, default=DEFAULT_THRESHOLD, help="任务组数量阈值")
    p.add_argument("--target-type", required=True, help="目标点类型（如 navigation）")

    args = parser.parse_args()

    if args.command == "scan":
        scan_and_print_stats(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
