#!/usr/bin/env python3

import numpy as np
from plyfile import PlyData
import argparse

def convert_ply_to_splat(ply_path, splat_path):
    print(f"正在读取 {ply_path} ...")
    plydata = PlyData.read(ply_path)
    v = plydata.elements[0].data

    print("正在处理数据...")
    # 提取位置
    positions = np.vstack([v['x'], v['y'], v['z']]).T
    
    # 提取球谐函数 (SH) 的直流分量 (DC) 并转换为 RGB (0-255)
    # SH_C0 = 0.28209479177387814
    colors = np.vstack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']]).T
    colors = (0.5 + 0.28209 * colors) * 255
    colors = np.clip(colors, 0, 255).astype(np.uint8)
    
    # 提取不透明度 (经过 sigmoid 激活)
    opacities = 1.0 / (1.0 + np.exp(-v['opacity']))
    opacities = (opacities * 255).clip(0, 255).astype(np.uint8)
    
    # 提取缩放系数 (经过 exp 激活)
    scales = np.exp(np.vstack([v['scale_0'], v['scale_1'], v['scale_2']]).T)
    
    # 提取旋转四元数并归一化
    rots = np.vstack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']]).T
    rots = rots / np.linalg.norm(rots, axis=-1, keepdims=True)
    # 将旋转映射到 0-255 以进行压缩
    rots = (rots * 128 + 128).clip(0, 255).astype(np.uint8)

    # 按照 Z 轴或某种启发式算法对点进行预排序（可选，但推荐）
    # 这里为了简便略过，前端 Three.js 视角变化时 anyway 会动态排序
    
    # 组装二进制格式 (每个 Splat 32 字节)
    # Position (3x float32) = 12 bytes
    # Scale (3x float32) = 12 bytes
    # Color (4x uint8, RGBA) = 4 bytes
    # Rotation (4x uint8) = 4 bytes
    print(f"正在写入 {splat_path} ...")
    with open(splat_path, 'wb') as f:
        for i in range(len(positions)):
            f.write(positions[i].astype(np.float32).tobytes())
            f.write(scales[i].astype(np.float32).tobytes())
            f.write(colors[i].tobytes())
            f.write(opacities[i].tobytes())
            f.write(rots[i].tobytes())
            
    print(f"✅ 转换完成！输出: {splat_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="输入文件 (例如: point_cloud.ply)")
    parser.add_argument("output", help="输出文件 (例如: point_cloud.splat)")
    args = parser.parse_args()
    
    convert_ply_to_splat(args.input, args.output)