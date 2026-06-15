#!/usr/bin/env python3

import argparse
import glob
import math
import os
import pickle
import re
import tempfile

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 设置快捷键
skipGroup = "a"  # 跳过当前任务组
skipExec = "s"  # 跳过当前执行
skipTarget = "d"  # 跳过当前目标点
returnLastTarget = "f"  # 返回上一个目标点
acceptTraj = "q"  # 轨迹有效
rejectTraj = "w"  # 轨迹无效
tbdTraj = "e"  # 轨迹暂定


def check_scene(scene_path):
    """检查 scene_path 对应场景下所有任务组中的所有轨迹质量"""

    # 获取有效数据
    valid_data = get_valid_data(scene_path)
    if not valid_data:
        print(f"  当前场景 {SCENE_NAME} 没有任何有效数据！\n")
        exit(1)

    # 获取历史检查数据
    check_results = load_check_results(CHECK_FILE)
    checked_data = set(check_results.keys())

    # 开始遍历任务组
    group = 1
    while group <= MAX_GROUP:
        group_skipped = False
        group_changed = False

        execution = 1
        while execution <= MAX_EXECUTION:
            execution_skipped = False

            target = 1
            while target <= MAX_TARGET:
                if (group, execution, target) not in valid_data:  # 跳过无效数据
                    target += 1
                    continue

                if (group, execution, target) in checked_data:  # 跳过历史记录过的数据
                    target += 1
                    continue

                res = check_results.get((group, execution, target))
                print(
                    f"正在检查: Scene {SCENE_NAME} | Group {group} | Execution {execution} | Target {target} | {res}"
                )
                replot_floor_plan(scene_path, group, execution, target)
                result = play_traj_views(scene_path, group, execution, target)

                if result == "skip_target":
                    print(f"  跳过: {SCENE_NAME}-{group}-{execution}-{target}\n")
                    target += 1
                    continue

                elif result == "skip_execution":
                    print(f"  跳过: {SCENE_NAME}-{group}-{execution}\n")
                    execution_skipped = True
                    execution += 1
                    break

                elif result == "skip_group":
                    print(f"  跳过: {SCENE_NAME}-{group}\n")
                    group_skipped = True
                    execution = MAX_EXECUTION + 1
                    break

                elif result == "prev_target":
                    found = False

                    # 1. 在当前执行中向前查找
                    for prev_t in range(target - 1, 0, -1):
                        if (group, execution, prev_t) in valid_data:
                            if (group, execution, prev_t) not in checked_data:
                                print(
                                    f"  返回: {SCENE_NAME}-{group}-{execution}-{prev_t}\n"
                                )
                                target = prev_t
                                found = True
                                break

                    # 2. 如果当前执行中没找到，到前一个执行中找
                    if not found and execution > 1:
                        for prev_e in range(execution - 1, 0, -1):
                            for prev_t in range(MAX_TARGET, 0, -1):
                                if (group, prev_e, prev_t) in valid_data:
                                    if (group, prev_e, prev_t) not in checked_data:
                                        print(
                                            f"  返回: {SCENE_NAME}-{group}-{prev_e}-{prev_t}\n"
                                        )
                                        execution = prev_e
                                        target = prev_t
                                        found = True
                                        break
                            if found:
                                break

                    # 3. 如果当前组中没找到，到前一个组中找
                    if not found and group > 1:
                        for prev_g in range(group - 1, 0, -1):
                            for prev_e in range(MAX_EXECUTION, 0, -1):
                                for prev_t in range(MAX_TARGET, 0, -1):
                                    if (prev_g, prev_e, prev_t) in valid_data:
                                        if (prev_g, prev_e, prev_t) not in checked_data:
                                            print(
                                                f"  返回: {SCENE_NAME}-{prev_g}-{prev_e}-{prev_t}\n"
                                            )
                                            group = prev_g
                                            execution = prev_e
                                            target = prev_t
                                            found = True
                                            group_changed = True
                                            group_skipped = False
                                            break
                                if found:
                                    break
                            if found:
                                break

                    if found:
                        continue
                    else:
                        print(f"  没有可返回的目标点！\n")
                        continue

                elif result == "accept_traj":
                    print(f"  通过: {SCENE_NAME}-{group}-{execution}-{target}\n")
                    update_check_results(
                        check_results, group, execution, target, "Accepted"
                    )
                    target += 1
                    continue

                elif result == "reject_traj":
                    print(f"  无效: {SCENE_NAME}-{group}-{execution}-{target}\n")
                    update_check_results(
                        check_results, group, execution, target, "Rejected"
                    )
                    target += 1
                    continue

                elif result == "tbd_traj":
                    print(f"  待定: {SCENE_NAME}-{group}-{execution}-{target}\n")
                    update_check_results(check_results, group, execution, target, "TBD")
                    target += 1
                    continue

            if group_changed or group_skipped:
                break

            if not execution_skipped:
                execution += 1

        if group_changed:
            continue

        if group_skipped:
            group += 1
            continue
        else:
            group += 1

    print(f"\n  场景 {SCENE_NAME} 检查完成！\n")


def replot_floor_plan(scene_path, group, execution, target):
    """为每个任务组绘制导航轨迹在其 floor_plan 上的投影"""

    #
    # 1. 读取轨迹数据
    #

    data_file = os.path.join(
        scene_path, str(group), str(execution), f"{execution}-{target}", "data.csv"
    )
    targets_file = os.path.join(
        scene_path,
        str(group),
        str(execution),
        f"{execution}-{target}",
        "target_points.csv",
    )

    if os.path.exists(data_file):
        data = pd.read_csv(data_file)
        positions, orientations = [], []

        # 读取轨迹点位置
        if (
            "位置X" in data.columns
            and "位置Y" in data.columns
            and "位置Z" in data.columns
        ):
            for _, row in data.iterrows():
                x = float(row["位置X"])
                y = float(row["位置Y"])
                z = float(row["位置Z"])
                positions.append((x, y, z))

            # if len(positions) > 0:
            #     print(f"  \n成功读取到 {len(positions)} 个轨迹点")
            #     print(f"  前5个点: {positions[:5]}")
            #     print(f"  后5个点: {positions[-5:]}")

        # 读取轨迹点位姿
        if (
            "姿态X" in data.columns
            and "姿态Y" in data.columns
            and "姿态Z" in data.columns
            and "姿态W" in data.columns
        ):
            for _, row in data.iterrows():
                qx = float(row["姿态X"])
                qy = float(row["姿态Y"])
                qz = float(row["姿态Z"])
                qw = float(row["姿态W"])
                orientations.append((qx, qy, qz, qw))

            # if len(orientations) > 0:
            #     print(f"  \n成功读取到 {len(orientations)} 个姿态点")
            #     print(f"  第一个姿态: {orientations[0]}")
            #     print(f"  最后一个姿态: {orientations[-1]}")
    else:
        print(f"  错误: 找不到轨迹数据文件: {data_file}")
        exit(1)

    # 读取目标点
    if os.path.exists(targets_file):
        targets = pd.read_csv(targets_file)
        last_position, last_orientation = None, None

        if len(targets) > 0:
            last_target = targets.iloc[-1]
            if (
                "位置X" in targets.columns
                and "位置Y" in targets.columns
                and "位置Z" in targets.columns
            ):
                last_position = (
                    float(last_target["位置X"]),
                    float(last_target["位置Y"]),
                    float(last_target["位置Z"]),
                )
            else:
                print(f"  错误: 目标点文件中缺少位置列！")
                exit(1)

            # 获取姿态数据
            if (
                "姿态X" in targets.columns
                and "姿态Y" in targets.columns
                and "姿态Z" in targets.columns
                and "姿态W" in targets.columns
            ):
                last_orientation = (
                    float(last_target["姿态X"]),
                    float(last_target["姿态Y"]),
                    float(last_target["姿态Z"]),
                    float(last_target["姿态W"]),
                )
            else:
                print(f"  错误: 目标点文件中缺少姿态列！")
                exit(1)
    else:
        print(f"  错误: 找不到目标点文件: {targets_file}")
        exit(1)

    positions.append(last_position)
    orientations.append(last_orientation)

    #
    # 2. 读取原始图像
    #

    fig = []
    pickle_path = os.path.join(scene_path, "scene_plans", f"floor_plan_{group}.pickle")
    with open(pickle_path, "rb") as f:
        fig = pickle.load(f)

    ax = fig.axes[0]
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(),
        by_label.keys(),
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0.0,
    )

    if fig is not None:
        ax = fig.axes[0]

        # 绘制轨迹位置点
        x_coords = [pos[0] for pos in positions]
        y_coords = [pos[1] for pos in positions]

        ax.plot(x_coords, y_coords, "b-", linewidth=1.5, alpha=0.7, zorder=1000)
        ax.scatter(
            x_coords, y_coords, color="blue", s=20, alpha=0.7, marker="o", zorder=1000
        )

        # 绘制轨迹位姿点 (垂直方向)
        def quaternion_to_yaw(qx, qy, qz, qw):
            siny_cosp = 2 * (qw * qz + qx * qy)
            cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            return yaw

        yaw_angles = []
        for qx, qy, qz, qw in orientations:
            yaw = quaternion_to_yaw(qx, qy, qz, qw)
            yaw_angles.append(yaw)

        for i in range(len(positions)):
            if i < len(yaw_angles):
                x, y = x_coords[i], y_coords[i]
                vertical_yaw = yaw_angles[i] + math.pi / 2
                arrow_length = 0.3
                dx = math.cos(vertical_yaw) * arrow_length
                dy = math.sin(vertical_yaw) * arrow_length
                ax.arrow(
                    x,
                    y,
                    dx,
                    dy,
                    head_width=0.05,
                    head_length=0.1,
                    fc="blue",
                    ec="blue",
                    alpha=0.3,
                    width=0.02,
                    zorder=1000,
                )

        # 绘制 Prompt
        cur_prompt = None
        prompts_file = os.path.join(scene_path, "scene_plans", "prompts.txt")
        if os.path.exists(prompts_file):
            with open(prompts_file, "r", encoding="utf-8") as f:
                content = f.read()

            pattern = rf"Group {group}\s*\n(.*?)(?=\nGroup |\Z)"
            match = re.search(pattern, content, re.DOTALL)

            if match:
                group_content = match.group(1).strip()
                lines = [
                    line.strip() for line in group_content.split("\n") if line.strip()
                ]

                if 0 < target <= len(lines):
                    cur_prompt = lines[target - 1]

        if cur_prompt:
            cur_prompt = f"Target {target}: {cur_prompt}"
            ax.set_title(
                cur_prompt,
                fontsize=16,
                fontweight="bold",
                pad=20,
                color="red",
                family="AR PL UKai CN",
            )
            # ax.set_title(cur_prompt, fontsize=16, fontweight='bold', pad=20, color='red')
        else:
            ax.set_title(
                f"Target {target}: No prompt",
                fontsize=16,
                fontweight="bold",
                pad=20,
                color="red",
            )

        # 临时显示图片 (窗口可视化)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
            temp_filename = tmp_file.name
            fig.savefig(temp_filename, dpi=100, bbox_inches="tight", format="png")
            plt.close(fig)
            display_img = cv2.imread(temp_filename)
            os.unlink(temp_filename)
            if display_img is None:
                print(f"  错误: 无法读取临时 floor plan 文件！")
                exit(1)
    else:
        print(f"  错误: 重新绘制 floor plan 失败！")
        exit(1)

    #
    # 3. 创建显示窗口
    #

    window_name = (
        f"Floor Plan | Scene: {SCENE_NAME} | Group:{group} | "
        f"Execution:{execution} | Target:{target}"
    )

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 900, 800)
    cv2.moveWindow(window_name, 900, 30)
    cv2.imshow(window_name, display_img)
    cv2.waitKey(1)


def play_traj_views(scene_path, group, execution, target):
    """循环播放导航轨迹的四方向视图变化"""

    # 读取图片路径
    images_dir = os.path.join(
        scene_path, str(group), str(execution), f"{execution}-{target}", "images"
    )
    if not os.path.exists(images_dir):
        print(f"  错误: 场景图片路径不存在 {images_dir}")
        exit(1)

    view_dirs = ["front", "back", "left", "right"]
    image_files = {}
    for view_dir in view_dirs:
        view_dir_path = os.path.join(images_dir, view_dir)
        if os.path.exists(view_dir_path):
            image_files[view_dir] = sorted(
                glob.glob(os.path.join(view_dir_path, "*.jpg"))
            )
        else:
            print(f"  错误: 场景图片路径不存在 {view_dir_path}")
            exit(1)

    # 创建显示窗口
    window_name = (
        f"Trajectory View | Scene: {SCENE_NAME} | Group:{group} | "
        f"Execution:{execution} | Target:{target}"
    )
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)
    cv2.moveWindow(window_name, 200, 30)

    cur_frame = 0
    max_frames = max(len(files) for files in image_files.values())
    if max_frames == 0:
        print("  错误: 场景图片数量不足！\n")
        exit(1)

    while True:
        # 添加图片
        images_to_show = []
        for view_dir in view_dirs:
            files = image_files[view_dir]
            if cur_frame < len(files):
                img = cv2.imread(files[cur_frame])
                if img is None:
                    print(f"  错误: 无法读取图片 {files[cur_frame]}\n")
                    exit(1)
            else:
                img = (
                    cv2.imread(files[-1])
                    if files
                    else np.zeros((640, 480, 3), dtype=np.uint8)
                )

            cv2.putText(
                img,
                view_dir.upper(),
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            images_to_show.append(img)

        # 显示图片 (统一图片尺寸)
        resized_images = []
        for img in images_to_show:
            resized = cv2.resize(img, (640, 480))
            resized_images.append(resized)

        top_row = np.hstack(resized_images[:2])
        bottom_row = np.hstack(resized_images[2:])
        combined = np.vstack((top_row, bottom_row))

        # 添加帧数文本
        frame_info = f"Frame: {cur_frame + 1}/{max_frames}"
        text_size = cv2.getTextSize(frame_info, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
        text_x = combined.shape[1] - text_size[0] - 20
        text_y = combined.shape[0] - 20
        padding = 10
        cv2.rectangle(
            combined,
            (text_x - padding, text_y - text_size[1] - padding),
            (text_x + text_size[0] + padding, text_y + padding),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            combined,
            frame_info,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        # 添加按键提示文本
        key_info1 = (
            f"{acceptTraj}:AcceptTraj  {rejectTraj}:RejectTraj  {tbdTraj}:TBDTraj"
        )
        key_info2 = (
            f"{skipGroup}:SkipGroup  {skipExec}:SkipExec  "
            f"{skipTarget}:SkipTarget  {returnLastTarget}:ReturnLastTarget"
        )

        key_text_size1 = cv2.getTextSize(key_info1, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        key_text_size2 = cv2.getTextSize(key_info2, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]

        key_text_x = 20
        padding = 5
        line_spacing = 20

        key_text_y2 = combined.shape[0] - 20
        key_text_y1 = key_text_y2 - key_text_size2[1] - line_spacing

        cv2.rectangle(
            combined,
            (key_text_x - padding, key_text_y1 - key_text_size1[1] - padding),
            (key_text_x + key_text_size1[0] + padding, key_text_y1 + padding),
            (0, 0, 0),
            -1,
        )
        cv2.rectangle(
            combined,
            (key_text_x - padding, key_text_y2 - key_text_size2[1] - padding),
            (key_text_x + key_text_size2[0] + padding, key_text_y2 + padding),
            (0, 0, 0),
            -1,
        )

        cv2.putText(
            combined,
            key_info1,
            (key_text_x, key_text_y1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            combined,
            key_info2,
            (key_text_x, key_text_y2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        # 显示窗口并检测按键
        cv2.imshow(window_name, combined)
        key = cv2.waitKey(100) & 0xFF

        if key == ord(skipGroup):
            cv2.destroyAllWindows()
            return "skip_group"
        elif key == ord(skipExec):
            cv2.destroyAllWindows()
            return "skip_execution"
        elif key == ord(skipTarget):
            cv2.destroyAllWindows()
            return "skip_target"
        elif key == ord(returnLastTarget):
            cv2.destroyAllWindows()
            return "prev_target"
        elif key == ord(acceptTraj):
            cv2.destroyAllWindows()
            return "accept_traj"
        elif key == ord(rejectTraj):
            cv2.destroyAllWindows()
            return "reject_traj"
        elif key == ord(tbdTraj):
            cv2.destroyAllWindows()
            return "tbd_traj"

        # 更新帧数
        cur_frame += 1
        if cur_frame >= max_frames:
            cur_frame = 0


def get_valid_data(scene_path):
    valid_data = []
    for group in range(1, MAX_GROUP + 1):
        for execution in range(1, MAX_EXECUTION + 1):
            for target in range(1, MAX_TARGET + 1):
                path = os.path.join(
                    scene_path,
                    str(group),
                    str(execution),
                    f"{execution}-{target}",
                    "images",
                )
                if os.path.exists(path):
                    valid_data.append((group, execution, target))
    return set(valid_data)


def load_check_results(check_file):
    check_results = {}

    if os.path.exists(check_file):
        with open(check_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            # 匹配结果行 (如: Group 1, Execution 1, Target 1: Accepted)
            if line.startswith("Group") and "Target" in line:
                parts = line.split(":")
                if len(parts) >= 2:
                    info_part = parts[0].strip()
                    result_part = parts[1].strip()

                    # 解析组、执行、目标信息
                    group_match = re.search(r"Group (\d+)", info_part)
                    exec_match = re.search(r"Execution (\d+)", info_part)
                    target_match = re.search(r"Target (\d+)", info_part)

                    if group_match and exec_match and target_match:
                        group = int(group_match.group(1))
                        execution = int(exec_match.group(1))
                        target = int(target_match.group(1))

                        if "Accepted" in result_part:
                            result = "Accepted"
                        elif "Rejected" in result_part:
                            result = "Rejected"
                        elif "TBD" in result_part:
                            result = "TBD"
                        else:
                            result = None

                        check_results[(group, execution, target)] = result
    return check_results


def update_check_results(check_results, group, execution, target, result):
    check_results[(group, execution, target)] = result

    # 统计结果
    stats = {"Accepted": 0, "Rejected": 0, "TBD": 0}
    for result_value in check_results.values():
        if result_value in stats:
            stats[result_value] += 1
        else:
            print(f"  错误: 未知结果格式: {result_value}")
            exit(1)

    # 写入文件
    with open(CHECK_FILE, "w", encoding="utf-8") as f:
        # 文件信息
        f.write(f"# 导航轨迹质量检查记录\n")
        f.write(f"# 场景名称: {SCENE_NAME}\n")
        f.write(f"# 最后检查时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# 检查用户: {os.getlogin()}\n")
        f.write("=" * 60 + "\n\n")

        # 统计汇总
        f.write(f"# 检查总数: {len(check_results)}\n")
        f.write(f"# 合格轨迹 (Accepted): {stats['Accepted']}\n")
        f.write(f"# 无效轨迹 (Rejected): {stats['Rejected']}\n")
        f.write(f"# 待定轨迹 (TBD): {stats['TBD']}\n")
        f.write("=" * 60 + "\n\n")

        # 详细结果 (格式: Group 1, Execution 1, Target 1: Accepted)
        sorted_keys = sorted(check_results.keys(), key=lambda x: (x[0], x[1], x[2]))
        for key in sorted_keys:
            group_num, exec_num, target_num = key
            result_value = check_results[key]
            f.write(
                f"Group {group_num}, Execution {exec_num}, Target {target_num}: {result_value}\n"
            )


if __name__ == "__main__":
    # 读取参数
    parser = argparse.ArgumentParser(description="检查场景的导航轨迹质量")
    parser.add_argument("--scene_path", type=str, required=True, help="场景路径")
    parser.add_argument("--max_group", type=int, default=10, help="最大任务组数量")
    parser.add_argument("--max_execution", type=int, default=3, help="最大执行次数")
    parser.add_argument("--max_target", type=int, default=5, help="最大目标点数量")

    args = parser.parse_args()
    if not os.path.exists(args.scene_path):
        print(f"  错误: 场景路径不存在 {args.scene_path}\n")
        exit(1)

    SCENE_NAME = os.path.basename(args.scene_path)
    MAX_GROUP = args.max_group
    MAX_EXECUTION = args.max_execution
    MAX_TARGET = args.max_target

    # 设置检查结果保存文件
    check_dir = os.path.join(os.path.dirname(args.scene_path), "check_results")
    if not os.path.exists(check_dir):
        os.mkdir(check_dir)
    CHECK_FILE = os.path.join(check_dir, f"{SCENE_NAME}.txt")

    # 开始检查
    check_scene(args.scene_path)
