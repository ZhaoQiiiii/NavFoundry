#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
from collections import Counter

import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("请安装 ultralytics: pip install ultralytics")


def get_direction_quaternion(direction):
    """计算相机朝向物体中心的四元数"""
    direction_norm = np.linalg.norm(direction)
    if direction_norm < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0])
    direction = direction / direction_norm
    forward = np.array([1.0, 0.0, 0.0])
    if np.dot(forward, direction) < -0.999:
        return np.array([0.0, 0.0, 1.0, 0.0])
    axis = np.cross(forward, direction)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = axis / axis_norm
    angle = np.arccos(np.clip(np.dot(forward, direction), -1.0, 1.0))
    sin_half = np.sin(angle / 2)
    cos_half = np.cos(angle / 2)
    return np.array([axis[0] * sin_half, axis[1] * sin_half, axis[2] * sin_half, cos_half])


def generate_360_traj(center, radius=2.0, num_frames=36, output_file="traj_tmp.txt"):
    """围绕物体中心生成 360 度环绕轨迹"""
    with open(output_file, 'w') as f:
        f.write("# timestamp x y z qx qy qz qw\n")
        for i in range(num_frames):
            angle = (i / num_frames) * 2 * np.pi
            # 在 XY 平面上环绕，Z 轴保持与物体相同
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            z = center[2]
            pos = np.array([x, y, z])

            # 计算朝向 (相机看向中心点)
            direction = center - pos
            q = get_direction_quaternion(direction)

            f.write(f"{i * 0.1:.2f} {pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f} "
                    f"{q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_json", type=str, required=True, help="原始输入的 JSON 文件路径")
    parser.add_argument("--output_json", type=str, required=True, help="修正后输出的 JSON 文件路径")
    parser.add_argument("--ply_file", type=str, required=True)
    parser.add_argument("--params_file", type=str, required=True)
    parser.add_argument("--renderer_script", type=str, required=True)
    parser.add_argument("--tmp_dir", type=str, default="./tmp_refinement")
    parser.add_argument("--yolo_model", type=str, default="yolov8n.pt")
    args = parser.parse_args()

    # 1. 加载数据与模型
    if not os.path.exists(args.labels_json):
        raise FileNotFoundError(f"找不到输入的 JSON 文件: {args.labels_json}")

    with open(args.labels_json, 'r') as f:
        labels_data = json.load(f)

    print(f"🚀 初始化 YOLO 模型: {args.yolo_model}")
    yolo_model = YOLO(args.yolo_model)

    os.makedirs(args.tmp_dir, exist_ok=True)
    traj_file = os.path.join(args.tmp_dir, "traj_360.txt")

    updated_count = 0

    # 2. 遍历每一个 Label
    for item in labels_data:
        obj_id = item.get("ins_id", "unknown")
        original_label = item.get("label", "unknown")
        bbox = item.get("bounding_box", [])

        print(f"\n==========================================")
        print(f"🔍 正在处理物体 ID: {obj_id} | 原始标签: {original_label}")

        if not bbox:
            print(f"⚠️ 未找到 bounding_box 数据，跳过此物体。")
            continue

        # 解析 bounding_box 并计算几何中心 (Centroid)
        try:
            x_coords = [pt["x"] for pt in bbox]
            y_coords = [pt["y"] for pt in bbox]
            z_coords = [pt["z"] for pt in bbox]
            center = np.array([
                sum(x_coords) / len(x_coords),
                sum(y_coords) / len(y_coords),
                sum(z_coords) / len(z_coords)
            ])
        except KeyError as e:
            print(f"⚠️ bounding_box 格式错误，缺少坐标轴 {e}，跳过此物体。")
            continue

        # [步骤 A] 为该物体生成 360 度环绕轨迹 (36帧，半径2米)
        generate_360_traj(center=center, radius=2.0, num_frames=36, output_file=traj_file)

        # [步骤 B] 调用离线渲染器渲染 RGB 图像序列
        render_out_dir = os.path.join(args.tmp_dir, f"render_{obj_id}")
        cmd = [
            "python3", args.renderer_script,
            "--ply_file", args.ply_file,
            "--params_file", args.params_file,
            "--traj_file", traj_file,
            "--output_dir", render_out_dir
        ]
        print(f"🎥 开始渲染 360 度视角 (围绕中心: {center.round(2)})...")
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # [步骤 C] 读取渲染出的 RGB 图像序列并运行 YOLO 检测
        rgb_folder = os.path.join(render_out_dir, "camera0", "rgb")
        if not os.path.exists(rgb_folder):
            print(f"⚠️ 未找到渲染输出目录: {rgb_folder}，跳过此物体。")
            continue

        print(f"🧠 YOLO 正在检测渲染图像...")
        results = yolo_model(rgb_folder, verbose=False)

        # 统计检测到的类别
        detected_labels = []
        for r in results:
            if len(r.boxes) > 0:
                top_class_idx = int(r.boxes.cls[0].item())
                detected_labels.append(yolo_model.names[top_class_idx])

        # [步骤 D] 多数投票与 JSON 更新
        if not detected_labels:
            print(f"📉 YOLO 未检测到任何物体，保留原始标签。")
            continue

        label_counts = Counter(detected_labels)
        majority_label, majority_count = label_counts.most_common(1)[0]

        print(f"📊 检测统计: {dict(label_counts)}")

        # 修正逻辑：多数标签与原标签不同，且具有一定绝对优势
        if majority_label != original_label and majority_count > (len(results) * 0.3):
            print(f"✅ 标签修正触发: [{original_label}] -> [{majority_label}]")
            item["label"] = majority_label
            updated_count += 1
        else:
            print(f"保持原始标签: [{original_label}]")

        # 清理当前物体的临时渲染文件
        shutil.rmtree(render_out_dir)

    # 3. 将修正后的结果写入**新**的 JSON 文件
    print(f"\n🎉 校验完毕！共修正了 {updated_count} 个标签。")
    print(f"📁 正在保存新的 JSON 文件至: {args.output_json}")
    with open(args.output_json, 'w') as f:
        json.dump(labels_data, f, indent=4, ensure_ascii=False)

    # 清理轨迹文件
    if os.path.exists(traj_file):
        os.remove(traj_file)


if __name__ == "__main__":
    main()
