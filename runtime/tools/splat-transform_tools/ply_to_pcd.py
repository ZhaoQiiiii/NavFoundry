#!/usr/bin/env python3
"""把 3DGS 的 PLY 转成 PCD（x y z intensity），供 SUPER 的 marsim LiDAR 渲染使用。"""

import argparse
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData


def read_ply(ply_path):
    ply = PlyData.read(str(ply_path))
    vertex = ply["vertex"].data
    names = vertex.dtype.names or ()
    for axis in ("x", "y", "z"):
        if axis not in names:
            raise SystemExit(f"{ply_path}: vertex 缺少字段 {axis}")

    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
    if "intensity" in names:
        intensity = np.asarray(vertex["intensity"], dtype=np.float32)
    else:
        intensity = np.zeros(len(xyz), dtype=np.float32)

    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite], intensity[finite]


def voxel_downsample(xyz, intensity, voxel):
    if voxel <= 0.0 or len(xyz) == 0:
        return xyz, intensity
    keys = np.floor(xyz / voxel).astype(np.int32)
    structured = keys.view([("x", np.int32), ("y", np.int32), ("z", np.int32)]).ravel()
    _, first = np.unique(structured, return_index=True)
    first.sort()
    return xyz[first], intensity[first]


def write_pcd(path, xyz, intensity):
    count = len(xyz)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {count}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {count}\n"
        "DATA binary\n"
    )
    data = np.column_stack([xyz, intensity]).astype("<f4")
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(data.tobytes())


def main():
    parser = argparse.ArgumentParser(description="PLY -> PCD (x y z intensity)")
    parser.add_argument("--ply", required=True, help="输入 3DGS PLY")
    parser.add_argument("--out", required=True, help="输出 PCD 路径")
    parser.add_argument("--voxel", type=float, default=0.05, help="体素降采样边长（米），0 表示不降采样")
    args = parser.parse_args()

    ply_path = Path(args.ply)
    if not ply_path.is_file():
        raise SystemExit(f"输入 PLY 不存在: {ply_path}")

    xyz, intensity = read_ply(ply_path)
    raw_count = len(xyz)
    xyz, intensity = voxel_downsample(xyz, intensity, args.voxel)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_pcd(out_path, xyz, intensity)

    print(f"[ply_to_pcd] {ply_path} -> {out_path}")
    print(f"[ply_to_pcd] 原始 {raw_count} 点，降采样后 {len(xyz)} 点（voxel={args.voxel} m）")


if __name__ == "__main__":
    sys.exit(main())
