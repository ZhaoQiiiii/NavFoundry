#!/usr/bin/env python3

import argparse
import os
import sys
from pathlib import Path
from typing import Literal, List

import cv2
import numpy as np
import torch
import yaml
from gsplat import rasterization
from plyfile import PlyData
from scipy.spatial.transform import Rotation
from tqdm import tqdm


class GsplatRendererOffline:
    def __init__(self, ply_file: Path, params_file: Path, output_dir: Path):
        self.device = str(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.output_dir = Path(output_dir)

        self.enable_rgb_save = True
        self.enable_depth_save = True

        # Gaussian Render Params (Default fallbacks)
        self.width = 640
        self.height = 480
        self.cx = 321.04638671875
        self.cy = 243.44969177246
        self.fx = 387.22924804687
        self.fy = 387.22924804687

        # Load render params & 3DGS model
        self.load_camera_params(params_file)
        self.means, self.quats, self.scales, self.colors, self.opacities = self.load_ply_to_gsplat(ply_file)

        # Extrinsic & Intrinsic matrix setup
        self.cam_names = ['camera0', 'camera1', 'camera2', 'camera3']  # 0:front, 1:back, 2:left, 3:right
        rotations = [
            np.eye(3, dtype=np.float32),
            Rotation.from_euler('y', 180, degrees=True).as_matrix(),
            Rotation.from_euler('y', -90, degrees=True).as_matrix(),
            Rotation.from_euler('y', 90, degrees=True).as_matrix()
        ]

        self.extrin_mats = []
        for cam_id in range(len(self.cam_names)):
            extrin_mat = np.eye(4, dtype=np.float32)
            extrin_mat[:3, 3] = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # translation
            extrin_mat[:3, :3] = rotations[cam_id]  # rotation
            self.extrin_mats.append(extrin_mat)  # [4, 4]

        self.intrin_mat = torch.tensor([[self.fx, 0.0, self.cx],
                                        [0.0, self.fy, self.cy],
                                        [0.0, 0.0, 1.0]],
                                       device=self.device, dtype=torch.float32).unsqueeze(0)  # [1, 3, 3]

        # Prepare output directories
        self.prepare_output_dirs()

    def prepare_output_dirs(self):
        for cam_name in self.cam_names:
            if self.enable_rgb_save:
                os.makedirs(self.output_dir / cam_name / "rgb", exist_ok=True)
            if self.enable_depth_save and cam_name == "camera0":
                os.makedirs(self.output_dir / cam_name / "depth", exist_ok=True)

    def load_camera_params(self, params_file: Path):
        if not params_file.exists():
            print(f"[ERROR] 参数文件不存在: {params_file}")
            sys.exit(1)

        try:
            with open(params_file, 'r') as f:
                params = yaml.safe_load(f)

            if 'render' in params:
                render_params = params['render']
                self.width = render_params.get('width', self.width)
                self.height = render_params.get('height', self.height)
                self.cx = render_params.get('cx', self.cx)
                self.cy = render_params.get('cy', self.cy)
                self.fx = render_params.get('fx', self.fx)
                self.fy = render_params.get('fy', self.fy)

            print(f"[INFO] 成功读取相机参数: size={self.width}x{self.height}, "
                  f"fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}")

        except Exception as e:
            print(f"[ERROR] 文件解析错误: {e}")
            sys.exit(1)

    def load_ply_to_gsplat(self, ply_path: Path):
        print(f"[INFO] 加载 PLY 文件: {ply_path} (Device: {self.device})")
        plydata = PlyData.read(ply_path)
        vertices_data = plydata['vertex'].data
        vertex_names = list(vertices_data.dtype.names)

        # 1. means
        means = torch.stack([
            torch.from_numpy(vertices_data['x'].astype(np.float32)),
            torch.from_numpy(vertices_data['y'].astype(np.float32)),
            torch.from_numpy(vertices_data['z'].astype(np.float32))], dim=1).to(self.device)

        # 2. colors
        if all(f'f_dc_{i}' in vertex_names for i in range(3)):
            colors = torch.stack([torch.from_numpy(vertices_data[f'f_dc_{i}'].astype(np.float32)) for i in range(3)], dim=1).to(self.device)
            colors = torch.sigmoid(colors).unsqueeze(0)
        else:
            colors = torch.ones((len(vertices_data), 3), dtype=torch.float32, device=self.device) * 0.8

        # 3. opacity
        if 'opacity' in vertex_names:
            opacities = torch.from_numpy(vertices_data['opacity'].astype(np.float32)).to(self.device)
            opacities = torch.sigmoid(opacities)
            opacities = opacities.squeeze(-1) if opacities.dim() == 2 else opacities
        else:
            opacities = torch.ones(len(vertices_data), dtype=torch.float32, device=self.device) * 0.8

        # 4. rotation (quats)
        if all(f'rot_{i}' in vertex_names for i in range(4)):
            rotations_np = np.column_stack([vertices_data[f'rot_{i}'] for i in range(4)]).astype(np.float32)
            norms = np.linalg.norm(rotations_np, axis=1, keepdims=True)
            quats = torch.from_numpy(rotations_np / norms).to(self.device)
        else:
            quats = torch.zeros((len(vertices_data), 4), dtype=torch.float32, device=self.device)
            quats[:, 0] = 1.0

        # 5. scales
        if all(f'scale_{i}' in vertex_names for i in range(3)):
            scales_np = np.column_stack([vertices_data[f'scale_{i}'] for i in range(3)]).astype(np.float32)
            scales = torch.from_numpy(np.exp(scales_np)).to(self.device)
        else:
            scales = torch.ones((len(vertices_data), 3), dtype=torch.float32, device=self.device) * 0.01

        return means, quats, scales, colors, opacities

    def create_camera_viewmat(self, position: np.ndarray, orientation: np.ndarray, cam_id=0):
        # 保持原本的坐标系变换逻辑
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

        mirror_rect = np.array([  # Z 轴镜像 (世界坐标系)
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, 1]
        ], dtype=np.float32)

        rotation_robot = Rotation.from_quat(orientation).as_matrix()
        rotation = rotation_compensation @ rotation_base @ rotation_robot @ mirror_rect
        translation = -rotation @ position

        viewmat = np.eye(4, dtype=np.float32)
        viewmat[:3, :3] = rotation
        viewmat[:3, 3] = translation
        viewmat = self.extrin_mats[cam_id] @ viewmat

        return torch.tensor(viewmat, device=self.device).unsqueeze(0)

    def render_with_gsplat(self, viewmats, Ks):
        render_mode: Literal["RGB+ED"] = "RGB+ED"

        render_colors, render_alphas, meta = rasterization(
            means=self.means, quats=self.quats, scales=self.scales,
            opacities=self.opacities, colors=self.colors, viewmats=viewmats, Ks=Ks,
            width=self.width, height=self.height,
            near_plane=0.01, far_plane=100.0,
            render_mode=render_mode, rasterize_mode="classic",
            camera_model="pinhole", packed=True
        )

        rgb = render_colors.squeeze(0)[..., :3]
        depth = render_colors.squeeze(0)[..., 3:4]
        alpha = render_alphas.squeeze(0)

        # 镜像处理 (保持原有逻辑)
        rgb = torch.flip(rgb, dims=[1])
        alpha = torch.flip(alpha, dims=[1])
        depth = torch.flip(depth, dims=[1])

        return rgb.detach().cpu().numpy(), alpha.detach().cpu().numpy(), depth.detach().cpu().numpy()

    def save_rgb(self, rgb: np.ndarray, frame_idx: int, cam_name: str):
        rgb_raw = (rgb * 255).astype(np.uint8)
        # OpenCV uses BGR, so convert RGB to BGR before saving
        bgr_raw = cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2BGR)
        save_path = self.output_dir / cam_name / "rgb" / f"{frame_idx:06d}.jpg"
        cv2.imwrite(str(save_path), bgr_raw)

    def save_depth(self, depth: np.ndarray, frame_idx: int, cam_name: str):
        depth_mm = depth * 1000.0
        depth_16uc1 = depth_mm.astype(np.uint16).clip(100, 20000)
        save_path = self.output_dir / cam_name / "depth" / f"{frame_idx:06d}.png"
        cv2.imwrite(str(save_path), depth_16uc1)

    def render_sequence(self, poses: List[dict]):
        """
        遍历位姿序列并进行渲染
        """
        print(f"\n[INFO] 开始渲染序列，共 {len(poses)} 帧...")

        for frame_idx, pose in enumerate(tqdm(poses, desc="Rendering Frames")):
            position = pose['position']
            orientation = pose['orientation']

            for cam_id, cam_name in enumerate(self.cam_names):
                viewmat = self.create_camera_viewmat(position, orientation, cam_id)
                rgb, alpha, depth = self.render_with_gsplat(viewmat, self.intrin_mat)

                if self.enable_rgb_save and rgb is not None:
                    self.save_rgb(rgb, frame_idx, cam_name)

                # 原逻辑仅给 camera0 生成 depth，你可以在此处修改
                if self.enable_depth_save and depth is not None and cam_id == 0:
                    self.save_depth(depth, frame_idx, cam_name)

        print(f"[INFO] 渲染完成! 结果保存在: {self.output_dir.resolve()}")


def load_trajectory_file(traj_file: Path) -> List[dict]:
    """
    解析相机轨迹文件，假设格式为 TUM (timestamp, x, y, z, qx, qy, qz, qw)
    或者以空格/逗号分隔的其他格式。
    """
    poses = []
    with open(traj_file, 'r') as f:
        for line in f:
            if line.startswith('#') or line.strip() == '':
                continue

            # 支持逗号或空格分割
            parts = line.strip().replace(',', ' ').split()
            if len(parts) >= 8:
                # 解析 TUM 格式
                poses.append({
                    'timestamp': float(parts[0]),
                    'position': np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float32),
                    'orientation': np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])], dtype=np.float32)
                })
    return poses


def main():
    parser = argparse.ArgumentParser(description="Offline 3DGS Renderer")
    parser.add_argument("--ply_file", type=Path, required=True, help="Path to 3dgs.ply")
    parser.add_argument("--params_file", type=Path, required=True, help="Path to renderer_params.yaml")
    parser.add_argument("--traj_file", type=Path, required=True, help="Path to trajectory text file (timestamp x y z qx qy qz qw)")
    parser.add_argument("--output_dir", type=Path, default="gsplat_output", help="Directory to save rendered RGB/Depth images")
    args = parser.parse_args()

    if not args.traj_file.exists():
        print(f"[ERROR] 轨迹文件不存在: {args.traj_file}")
        sys.exit(1)

    poses = load_trajectory_file(args.traj_file)
    if len(poses) == 0:
        print("[ERROR] 从轨迹文件中未读取到有效位姿！")
        sys.exit(1)

    renderer = GsplatRendererOffline(
        ply_file=args.ply_file,
        params_file=args.params_file,
        output_dir=args.output_dir
    )

    renderer.render_sequence(poses)


if __name__ == "__main__":
    main()
