#!/usr/bin/env python3

import argparse
import os
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description="采集数据目录归档工具")
    parser.add_argument("--source-dir", required=True, help="源数据目录")
    parser.add_argument("--target-dir", required=True, help="目标存储目录")
    parser.add_argument("--target-name", default=None, help="显式指定本次归档的组目录名")
    parser.add_argument(
        "--start-index", type=int, default=1,
        help="目标目录起始编号；续采时从已有目标之后继续")
    args = parser.parse_args()
    if args.start_index < 1:
        parser.error("--start-index 必须为正整数")

    source_dir = args.source_dir
    target_dir = args.target_dir

    # 查找现有记录的最大编号
    last_num = 0
    if os.path.isdir(target_dir):
        for entry in os.listdir(target_dir):
            entry_path = os.path.join(target_dir, entry)
            if os.path.isdir(entry_path) and entry.isdigit():
                num = int(entry)
                if num > last_num:
                    last_num = num

    new_num = last_num + 1
    target_name = args.target_name if args.target_name is not None else str(new_num)
    target_dir = os.path.join(target_dir, target_name)
    os.makedirs(target_dir, exist_ok=True)

    folders = []
    if os.path.isdir(source_dir):
        folders = sorted(
            [d for d in os.listdir(source_dir) if d.isdigit() and os.path.isdir(os.path.join(source_dir, d))],
            key=int,
        )

    print(f"[Data Organizer] 找到 {len(folders)} 个文件夹需要归档！")

    for index, source_folder in enumerate(folders, start=args.start_index):
        target_folder = os.path.join(target_dir, str(index))
        if os.path.exists(target_folder):
            print(f"[Data Organizer] 错误: 目标已存在 {target_folder}", file=sys.stderr)
            sys.exit(1)
        print(f"[Data Organizer]   复制文件夹 {source_folder} -> {index}")
        try:
            shutil.copytree(
                os.path.join(source_dir, source_folder),
                target_folder,
            )
        except Exception as e:
            print(f"[Data Organizer] 错误: 复制 {source_folder} 失败 - {e}", file=sys.stderr)
            sys.exit(1)

    print(f"[Data Organizer] 归档完成: {len(folders)} 个文件夹")
    print(f"[Data Organizer] 原始文件在: {source_dir}")
    print(f"[Data Organizer] 归档文件在: {target_dir}")


if __name__ == "__main__":
    main()
