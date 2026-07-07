#!/usr/bin/env python3

"""
将采集数据按指定数量分组存储在目标目录里。

新文件夹命名为 1 2 3 ...，执行目录下的目标点文件夹按目标序号命名为 1 2 3 ...。
例如: 1/2/4 表示 第一个任务组 / 第二次执行 / 第四个目标点 的数据。

用法: python3 data_organizer.py <files_per_group> <source_dir> <target_dir>
"""

import argparse
import os
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description="采集数据目录归档工具")
    parser.add_argument("--files-per-group", type=int, required=True, help="每组文件夹数量")
    parser.add_argument("--source-dir", required=True, help="源数据目录")
    parser.add_argument("--target-dir", required=True, help="目标存储目录")
    args = parser.parse_args()

    files_per_group = args.files_per_group
    source_dir = args.source_dir
    target_dir = args.target_dir

    print(f"参数设置：每组 {files_per_group} 个文件夹")
    print(f"源目录: {source_dir}")
    print(f"目标目录: {target_dir}")

    # 查找现有记录的最大编号
    last_num = 0
    if os.path.isdir(target_dir):
        for entry in os.listdir(target_dir):
            entry_path = os.path.join(target_dir, entry)
            if os.path.isdir(entry_path) and entry.isdigit():
                num = int(entry)
                if num > last_num:
                    last_num = num

    # 创建新的记录目录
    new_num = last_num + 1
    target_dir = os.path.join(target_dir, str(new_num))
    os.makedirs(target_dir, exist_ok=True)

    # 获取所有数字文件夹并排序
    folders = []
    if os.path.isdir(source_dir):
        folders = sorted(
            [d for d in os.listdir(source_dir) if d.isdigit()],
            key=int,
        )

    print(f"找到 {len(folders)} 个文件夹需要重新组织")

    # 计算需要创建多少个组文件夹
    total_folders = len(folders)
    groups = (total_folders + files_per_group - 1) // files_per_group  # 向上取整

    print(f"将创建 {groups} 个组文件夹，每组最多 {files_per_group} 个文件夹")

    # 处理每组文件夹
    for group in range(1, groups + 1):
        group_dir = os.path.join(target_dir, str(group))
        os.makedirs(group_dir, exist_ok=True)
        print(f"创建组文件夹: {group}")

        # 处理当前组的文件夹
        for i in range(1, files_per_group + 1):
            folder_index = (group - 1) * files_per_group + i - 1

            # 检查是否还有文件夹需要处理
            if folder_index < total_folders:
                source_folder = folders[folder_index]
                target_folder = os.path.join(group_dir, str(i))

                print(f"  复制文件夹 {source_folder} -> {i}")

                # 复制文件夹及其内容
                try:
                    shutil.copytree(
                        os.path.join(source_dir, source_folder),
                        target_folder,
                    )
                    print(f"    成功复制: {source_folder} -> {i}")
                except Exception as e:
                    print(f"    错误: 复制 {source_folder} 失败 - {e}")
                    sys.exit(1)

        print(f"组 {group} 处理完成")
        print("---")

    print("所有文件夹重新组织完成！")
    print(f"原始文件在: {source_dir}")
    print(f"重新组织的文件在: {target_dir}")

    # 显示结果统计
    print()
    print("结果统计:")
    total_copied = 0
    for group in range(1, groups + 1):
        group_dir = os.path.join(target_dir, str(group))
        if os.path.isdir(group_dir):
            count = len(os.listdir(group_dir))
            print(f"  组 {group}: {count} 个文件夹")
            total_copied += count
    print(f"总共复制了 {total_copied} 个文件夹")


if __name__ == "__main__":
    main()
