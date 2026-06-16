#!/usr/bin/env python3

"""
3DGS 点云去噪脚本 — 输出清洗后的 PLY，统一 gridmap_builder 和 gspc_publisher 的输入

处理：
  - sigmoid(opacity) > opacity_thr 过滤低透明度浮点
  - 可选: 百分位裁剪剔除极端离群点

输出: {scene}_denoised.ply (保留原始 PLY 的所有字段，仅过滤行)

用法:
  python3 gs_denoise.py --scene-path <path> [--opacity-thr 0.3] [--bounds-pct 0.1]
"""

import argparse
import os
import sys

import numpy as np
from plyfile import PlyData, PlyElement


def main():
    parser = argparse.ArgumentParser(description="3DGS 点云去噪")
    parser.add_argument("--scene-path", required=True, help="场景目录 (含 3dgs.ply)")
    parser.add_argument("--ply-name", default="3dgs.ply", help="输入 PLY 文件名")
    parser.add_argument("--opacity-thr", type=float, default=0.3, help="sigmoid(opacity) 过滤阈值")
    parser.add_argument("--bounds-pct", type=float, default=0.1, help="边界百分位裁剪 (0=不裁剪)")
    parser.add_argument("--out-name", default=None, help="输出文件名 (默认 {ply_name}_denoised.ply)")
    args = parser.parse_args()

    ply_file = os.path.join(args.scene_path, args.ply_name)
    if not os.path.exists(ply_file):
        print(f"错误: PLY 不存在: {ply_file}")
        sys.exit(1)

    if args.out_name:
        out_file = os.path.join(args.scene_path, args.out_name)
    else:
        base, _ = os.path.splitext(args.ply_name)
        out_file = os.path.join(args.scene_path, f"{base}_denoised.ply")

    # 1. 加载
    print(f"加载: {ply_file}")
    plydata = PlyData.read(ply_file)
    v = plydata["vertex"].data
    names = v.dtype.names
    n_total = len(v)
    print(f"  总点数: {n_total}")
    print(f"  字段: {list(names)}")

    xyz = np.stack(
        [
            v["x"].astype(np.float64),
            v["y"].astype(np.float64),
            v["z"].astype(np.float64),
        ],
        axis=1,
    )

    mask = np.ones(n_total, dtype=bool)
    removed_opacity = 0
    removed_bounds = 0

    # 2. 透明度过滤
    if "opacity" in names:
        opacity_raw = v["opacity"].astype(np.float64)
        opacity = 1.0 / (1.0 + np.exp(-opacity_raw))  # sigmoid
        keep = opacity > args.opacity_thr
        removed_opacity = (~keep).sum()
        mask &= keep
        print(f"  透明度过滤: 移除 {removed_opacity} 点 (opacity <= {args.opacity_thr})")
    else:
        print("  警告: 无 opacity 字段，跳过透明度过滤")

    # 3. 百分位裁剪 (离群点剔除)
    if args.bounds_pct > 0:
        lo = np.percentile(xyz, args.bounds_pct, axis=0)
        hi = np.percentile(xyz, 100.0 - args.bounds_pct, axis=0)
        in_bound = np.all((xyz >= lo) & (xyz <= hi), axis=1)
        removed_bounds = (~in_bound).sum()
        mask &= in_bound
        print(f"  离群点剔除: 移除 {removed_bounds} 点 ({args.bounds_pct}%~{100.0-args.bounds_pct}% 百分位外)")

    # 4. 写出清洗后的 PLY
    n_removed = (~mask).sum()
    n_kept = mask.sum()

    if n_removed == 0:
        print("  无点被移除，无需重写")
        return

    filtered = v[mask]
    el = PlyElement.describe(filtered, "vertex")
    PlyData([el], text=plydata.text).write(out_file)

    print(f"  输出: {out_file}")
    print(f"  保留: {n_kept}/{n_total} ({100.0*n_kept/n_total:.1f}%), 移除: {n_removed}")


if __name__ == "__main__":
    main()
