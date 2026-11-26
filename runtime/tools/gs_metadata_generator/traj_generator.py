#!/usr/bin/env python3
import numpy as np
import argparse

def get_direction_quaternion(direction):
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

    return np.array([
        axis[0] * sin_half,
        axis[1] * sin_half,
        axis[2] * sin_half,
        cos_half
    ])

def generate_square_traj(output_file):
    camera_poses = []
    num_frames_per_side = 25
    vertices = [
        (0.0, 0.0, 1.5),
        (5.0, 0.0, 1.5),
        (5.0, -5.0, 1.5),
        (0.0, -5.0, 1.5)
    ]
    path_segments = [
        (vertices[0], vertices[1]),
        (vertices[1], vertices[2]),
        (vertices[2], vertices[3]),
        (vertices[3], vertices[0])
    ]

    for segment_idx, (start_point, end_point) in enumerate(path_segments):
        direction_vector = np.array([
            end_point[0] - start_point[0],
            end_point[1] - start_point[1],
            0.0
        ])

        segment_orientation = get_direction_quaternion(direction_vector)

        for i in range(num_frames_per_side):
            t = i / (num_frames_per_side - 1) if num_frames_per_side > 1 else 0
            position = (
                start_point[0] * (1 - t) + end_point[0] * t,
                start_point[1] * (1 - t) + end_point[1] * t,
                start_point[2]
            )

            camera_poses.append({
                'position': np.array(position),
                'orientation': segment_orientation
            })

    # 将生成的轨迹保存为 TUM 格式 (timestamp, x, y, z, qx, qy, qz, qw)
    with open(output_file, 'w') as f:
        f.write("# timestamp x y z qx qy qz qw\n")
        for idx, pose in enumerate(camera_poses):
            timestamp = float(idx) * 0.1  # 模拟时间戳
            p = pose['position']
            q = pose['orientation']
            f.write(f"{timestamp:.2f} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}\n")
    
    print(f"[INFO] 成功生成 {len(camera_poses)} 帧 Square 轨迹，保存至 {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="traj_square.txt", help="Output trajectory file path")
    args = parser.parse_args()
    
    generate_square_traj(args.output)