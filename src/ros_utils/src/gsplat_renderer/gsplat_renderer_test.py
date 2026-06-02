#!/usr/bin/env python3

import argparse
import os
import shutil
import time
from typing import Literal

import numpy as np
import torch
from PIL import Image
from gsplat import rasterization
from plyfile import PlyData
from scipy.spatial.transform import Rotation


def load_ply_to_gsplat(ply_path, device="cuda"):
    print(f"加载 PLY 文件: {ply_path}")
    print(f"使用设备: {device}")
    plydata = PlyData.read(ply_path)
    vertices = plydata['vertex']
    vertices_data = vertices.data  # 直接访问 PlyElement 的内部 numpy 数组
    vertex_names = list(vertices_data.dtype.names)  # 获取属性名称
    # print(f"找到的属性 ({len(vertex_names)}个): {vertex_names}")

    # 1. means
    if not all(coord in vertex_names for coord in ['x', 'y', 'z']):
        raise ValueError("错误: PLY 文件中缺少 x, y, z 坐标！")
    means = torch.stack([
        torch.from_numpy(vertices_data['x'].astype(np.float32)),
        torch.from_numpy(vertices_data['y'].astype(np.float32)),
        torch.from_numpy(vertices_data['z'].astype(np.float32))], dim=1).to(device)  # [N, 3]

    # 2. colors
    if all(f'f_dc_{i}' in vertex_names for i in range(3)):  # 3DGS 格式
        colors = torch.stack([torch.from_numpy(vertices_data[f'f_dc_{i}'].astype(np.float32)) for i in range(3)], dim=1).to(device)
        colors = torch.sigmoid(colors)  # 必须使用 sigmoid 激活 --> [0,1]
        colors = colors.unsqueeze(0)  # [1, N, 3]
    else:
        print("警告: 未找到颜色属性，使用默认颜色！")
        colors = torch.ones((len(vertices_data), 3), dtype=torch.float32, device=device) * 0.8

    # 3. opacity
    if 'opacity' in vertex_names:
        opacities = torch.from_numpy(vertices_data['opacity'].astype(np.float32)).to(device)
        opacities = torch.sigmoid(opacities)
        opacities = opacities.squeeze(-1) if opacities.dim() == 2 else opacities  # [N]
    else:
        print("警告: 未找到不透明度属性，使用默认值！")
        opacities = torch.ones(len(vertices_data), dtype=torch.float32, device=device) * 0.8

    # 4. rotation (quats)
    if all(f'rot_{i}' in vertex_names for i in range(4)):
        rotations_np = np.column_stack([vertices_data[f'rot_{i}'] for i in range(4)]).astype(np.float32)
        norms = np.linalg.norm(rotations_np, axis=1, keepdims=True)
        rotations_np = rotations_np / norms
        quats = torch.from_numpy(rotations_np).to(device)  # [N, 4]
    else:
        print("警告: 未找到旋转属性，使用默认旋转！")
        quats = torch.zeros((len(vertices_data), 4), dtype=torch.float32, device=device)
        quats[:, 0] = 1.0

    # 5. scales
    if all(f'scale_{i}' in vertex_names for i in range(3)):
        scales_np = np.column_stack([vertices_data[f'scale_{i}'] for i in range(3)]).astype(np.float32)
        scales_np = np.exp(scales_np)
        scales = torch.from_numpy(scales_np).to(device)  # [N, 3]
    else:
        print("警告: 未找到尺度属性，使用默认尺度！")
        scales = torch.ones((len(vertices_data), 3), dtype=torch.float32, device=device) * 0.01

    print(f"\n参数检查:")
    print(f"  means: {means.shape}")
    print(f"  colors: {colors.shape}")
    print(f"  opacities: {opacities.shape}")
    print(f"  quats: {quats.shape}")
    print(f"  scales: {scales.shape}")
    return means, quats, scales, colors, opacities


def create_camear_poses(squence):
    camera_poses = []

    if squence == "single":
        camera_poses.append({
            'position': np.array([0.0, 0.0, 1.5]),
            'orientation': np.array([0.000, 0.000, 0.000, 1.000])
        })

    elif squence == "straight":
        num_frames = 50
        step_size = 0.1

        start_x = 0.0
        y = 0.0
        z = 2.0
        for i in range(num_frames):
            x = start_x + i * step_size
            camera_poses.append({
                'position': np.array([x, y, z]),
                'orientation': np.array([0.0, 0.0, -0.3826834, 0.9238795])
            })

        # x = 0.0
        # start_y = 0.0
        # z = 2.0
        # for i in range(num_frames):
        #     y = start_y + i * step_size
        #     camera_poses.append({
        #         'position': np.array([x, y, z]),
        #         'orientation': np.array([0.0, 0.0, -0.3826834, 0.9238795])
        #     })

        # x = 0.0
        # y = 0.0
        # start_z = 2.0
        # for i in range(num_frames):
        #     z = start_z + i * step_size
        #     camera_poses.append({
        #         'position': np.array([x, y, z]),
        #         'orientation': np.array([0.0, 0.0, -0.3826834, 0.9238795])
        #     })

    elif squence == "square":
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

        def get_direction_quaternion(direction):
            direction_norm = np.linalg.norm(direction)
            if direction_norm < 1e-6:
                return np.array([0.0, 0.0, 0.0, 1.0])

            direction = direction / direction_norm

            # 计算从(1,0,0)到目标方向的四元数
            # 使用叉乘计算旋转轴
            forward = np.array([1.0, 0.0, 0.0])

            # 检查是否方向相反
            if np.dot(forward, direction) < -0.999:
                # 方向完全相反，绕Z轴旋转180度
                return np.array([0.0, 0.0, 1.0, 0.0])

            # 计算旋转轴和角度
            axis = np.cross(forward, direction)
            axis_norm = np.linalg.norm(axis)

            if axis_norm < 1e-6:
                # 方向相同
                return np.array([0.0, 0.0, 0.0, 1.0])

            axis = axis / axis_norm
            angle = np.arccos(np.clip(np.dot(forward, direction), -1.0, 1.0))

            # 创建四元数
            sin_half = np.sin(angle / 2)
            cos_half = np.cos(angle / 2)

            return np.array([
                axis[0] * sin_half,
                axis[1] * sin_half,
                axis[2] * sin_half,
                cos_half
            ])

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

    return camera_poses


def create_camera_matrix(position, orientation, cx, cy, fx, fy, device="cuda"):
    # 1. 计算坐标变换关系 (ROS [World Frame] --> 3DGS [Camera Frame])

    # [Camera Frame] (right-hand)
    # +x: Right direction (perpendicular to view direction)
    # +y: Upward direction (+z to +x xdot)
    # +z: Backward direction (reverse to view direction)

    rotation_base = np.array([
        [1, 0, 0],  # 世界X → 相机X
        [0, 0, -1],  # 世界Y → 相机-Z
        [0, -1, 0]  # 世界Z → 相机-Y
    ], dtype=np.float32)

    rotation_compensation = np.array([  # Y 轴旋转 90 度 (相机坐标系)
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0]
    ], dtype=np.float32)

    mirror_cam = np.array([  # Z 轴镜像 (世界坐标系)
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, 1]
    ], dtype=np.float32)

    rotation_cam = Rotation.from_quat(orientation).as_matrix()  # 相机位姿 (世界坐标系)

    rotation = rotation_compensation @ rotation_base @ rotation_cam @ mirror_cam
    translation = -rotation @ position

    # 2. 计算相机视图矩阵 Viewmat = [R | t]
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = rotation
    viewmat[:3, 3] = translation
    viewmat = torch.tensor(viewmat, device=device).unsqueeze(0)  # [1, 4, 4]

    # 3. 计算相机内参矩阵 K
    K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                     device=device, dtype=torch.float32).unsqueeze(0)  # [1, 3, 3]

    return viewmat, K


def render_with_gsplat(means, quats, scales, opacities, colors, viewmats, Ks, width, height):
    """
    Input:
        means: [N, 3]
        quats: [N, 4]
        scales: [N, 3]
        opacities: [N]
        colors: [N, 3]
        viewmats: [1, 4, 4]
        Ks: [1, 3, 3]

    Output:
        rgb: [H, W, 3] or None
        alpha: [H, W, 1]
        depth: [H, W, 1] or None
    """

    # 1. 设置渲染模式
    # RGB: colored image
    # D: accumulated depth
    # ED: expected depth
    render_mode: Literal["RGB", "D", "ED", "RGB+D", "RGB+ED"] = "RGB+ED"

    # 2. 使用 gsplat 渲染图像
    render_colors, render_alphas, meta = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        near_plane=0.1,
        far_plane=100.0,
        radius_clip=3.0,
        eps2d=0.3,
        tile_size=16,
        backgrounds=None,
        render_mode=render_mode,
        sparse_grad=False,
        absgrad=False,
        rasterize_mode="classic",
        camera_model="pinhole",
        packed=True
    )

    # 3. 处理渲染结果
    rgb = depth = None
    if render_mode == "RGB":
        # render_colors: [1, H, W, 3]
        rgb = render_colors.squeeze(0)  # [H, W, 3]

    elif render_mode == "D" or render_mode == "ED":
        # render_colors: [1, H, W, 1]
        depth = render_colors.squeeze(0)  # [H, W, 1]

    elif render_mode == "RGB+D" or render_mode == "RGB+ED":
        # render_colors: [1, H, W, 4]
        rgb = render_colors.squeeze(0)[..., :3]  # [H, W, 3]
        depth = render_colors.squeeze(0)[..., 3:4]  # [H, W, 1]

    alpha = render_alphas.squeeze(0)  # [1, H, W, 1] -> [H, W, 1]

    # 4. 镜像处理
    rgb = torch.flip(rgb, dims=[1]) if rgb is not None else None
    alpha = torch.flip(alpha, dims=[1]) if alpha is not None else None
    depth = torch.flip(depth, dims=[1]) if depth is not None else None
    return rgb, alpha, depth


def save_results(rgb, alpha, depth, rgb_dir, alpha_dir, depth_dir, frame_idx):
    # rgb: [H, W, 3]
    # alpha: [H, W, 1]
    # depth: [H, W, 1]

    print('\n渲染成功:')
    prefix = f"{frame_idx + 1:03d}"

    # 1. 保存 RGB 图像
    if rgb is not None:
        rgb_np = rgb.cpu().numpy()
        rgb_np = (rgb_np * 255).astype(np.uint8) if rgb_np.max() <= 1.0 else rgb_np.astype(np.uint8)

        rgb_path = os.path.join(rgb_dir, f"{prefix}_rgb.png")
        Image.fromarray(rgb_np).save(rgb_path)
        print(f"  已保存 RGB: {rgb_path}")

    # 2. 保存 Alpha 图像
    if alpha is not None:
        alpha_np = alpha.squeeze(-1).cpu().numpy()  # [H, W, 1] -> [H, W]
        alpha_np = (np.clip(alpha_np, 0, 1) * 255).astype(np.uint8)  # 归一化到 [0, 1] 并转为 uint8

        alpha_path = os.path.join(alpha_dir, f"{prefix}_alpha.png")
        Image.fromarray(alpha_np, mode='L').save(alpha_path)
        print(f"  已保存 Alpha: {alpha_path}")

    # 3. 保存 Depth 图像
    if depth is not None:
        depth_np = depth.squeeze(-1).cpu().numpy()
        depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=0.0, neginf=0.0)

        depth_raw_dir = os.path.join(depth_dir, "raw")
        depth_viz_dir = os.path.join(depth_dir, "viz")
        os.makedirs(depth_raw_dir, exist_ok=True)
        os.makedirs(depth_viz_dir, exist_ok=True)

        # 1. 保存物理值版本 (近黑远白)
        depth_mm = depth_np * 1000
        depth_16bit_raw = np.clip(depth_mm, 0, 65535).astype(np.uint16)
        depth_raw_path = os.path.join(depth_raw_dir, f"{prefix}_depth_raw.png")
        Image.fromarray(depth_16bit_raw, mode='I;16').save(depth_raw_path)
        print(f"  已保存 Depth_raw: {depth_raw_path}")

        # 2. 保存可视化版本 (近白远黑)
        # if depth_mm.max() > 0:
        #     depth_normalized = depth_mm / depth_mm.max()
        #     depth_inverted = (1.0 - depth_normalized) * 65535
        #     depth_16bit_viz = depth_inverted.astype(np.uint16)
        # else:
        #     depth_16bit_viz = np.zeros_like(depth_mm, dtype=np.uint16)
        #
        # depth_viz_path = os.path.join(depth_viz_dir, f"{prefix}_depth_viz.png")
        # Image.fromarray(depth_16bit_viz, mode='I;16').save(depth_viz_path)
        # print(f"  已保存 Depth_viz: {depth_viz_path}")


def main():
    parser = argparse.ArgumentParser(description="使用 gsplat 渲染 3DGS")
    parser.add_argument("--model", type=str, default="3dgs.ply")
    parser.add_argument("--output", type=str, default="test_gsplat")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--cx", type=float, default=321.04638671875)
    parser.add_argument("--cy", type=float, default=243.44969177246)
    parser.add_argument("--fx", type=float, default=387.22924804687)
    parser.add_argument("--fy", type=float, default=387.22924804687)
    parser.add_argument("--sequence", type=str, choices=["single", "straight", "square"], default="square")
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()
    if not os.path.exists(args.model):
        print(f"错误: PLY 文件不存在: {args.model}")
        exit(1)

    # 1. 加载 3DGS 模型
    device = str(torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"))
    means, quats, scales, colors, opacities = load_ply_to_gsplat(args.model, device)

    # 2. 生成相机位置序列
    camera_poses = create_camear_poses(args.sequence)

    # 3. 创建输出目录
    base_dir = args.output
    rgb_dir = os.path.join(base_dir, "rgb_image")
    alpha_dir = os.path.join(base_dir, "alpha_image")
    depth_dir = os.path.join(base_dir, "depth_image")
    for dir_path in [rgb_dir, alpha_dir, depth_dir]:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)

    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(alpha_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    print(f"\n基本配置:")
    print(f"  相机序列: {args.sequence}")
    print(f"  相机位置数量: {len(camera_poses)}")
    print(f"  图像尺寸: {args.width}x{args.height}")
    print(f"  输出目录: {base_dir}")

    # 4. 渲染所有相机位姿
    total_start_time = time.time()
    render_times = []
    for idx, camera_pose in enumerate(camera_poses):
        print(f"\n{'=' * 50}")
        print(f"渲染位置 {idx + 1}/{len(camera_poses)}")
        print(f"相机位置: [{camera_pose['position'][0]:.3f}, "
              f"{camera_pose['position'][1]:.3f}, "
              f"{camera_pose['position'][2]:.3f}]")
        frame_start_time = time.time()

        # 创建相机矩阵
        viewmat, K = create_camera_matrix(
            position=camera_pose['position'],
            orientation=camera_pose['orientation'],
            cx=args.cx,
            cy=args.cy,
            fx=args.fx,
            fy=args.fy,
            device=device
        )

        # 渲染图像
        with torch.no_grad():
            rgb, alpha, depth = render_with_gsplat(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmat,
                Ks=K,
                width=args.width,
                height=args.height
            )

        # 保存结果 & 统计信息
        save_results(rgb, alpha, depth, rgb_dir, alpha_dir, depth_dir, idx)

        frame_time = time.time() - frame_start_time
        render_times.append(frame_time)
        print(f"\n本帧渲染时间: {frame_time:.3f} 秒")
        print(f"本帧渲染频率: {1.0 / frame_time:.2f} FPS")

        depth_np = depth.cpu().numpy()
        valid_mask = depth_np > 0
        if np.any(valid_mask):
            valid_depths = depth_np[valid_mask]
            print(f"深度统计:")
            print(f"  有效像素: {np.sum(valid_mask)}/{depth_np.size} ({np.mean(valid_mask):.1%})")
            print(f"  最小深度: {valid_depths.min():.3f} 米")
            print(f"  最大深度: {valid_depths.max():.3f} 米")
        else:
            print("警告: 没有有效深度值！")

    # 5. 打印总体统计信息
    total_time = time.time() - total_start_time
    print(f"\n{'=' * 50}")
    print(f"所有渲染完成! 共 {len(camera_poses)} 张图像")
    print(f"总体渲染统计:")
    print(f"  总耗时: {total_time:.2f} 秒")

    if render_times:
        avg_frame_time = sum(render_times) / len(render_times)
        min_frame_time = min(render_times)
        max_frame_time = max(render_times)
        std_frame_time = np.std(render_times) if len(render_times) > 1 else 0
        print(f"  平均每帧时间: {avg_frame_time:.3f} 秒")
        print(f"  最快帧: {min_frame_time:.3f} 秒")
        print(f"  最慢帧: {max_frame_time:.3f} 秒")
        print(f"  时间标准差: {std_frame_time:.3f} 秒")
        print(f"  平均频率: {1.0 / avg_frame_time:.2f} FPS")
        print(f"  最高频率: {1.0 / min_frame_time:.2f} FPS")
        print(f"  最低频率: {1.0 / max_frame_time:.2f} FPS")


if __name__ == "__main__":
    main()

