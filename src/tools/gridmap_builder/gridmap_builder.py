#!/usr/bin/env python3
"""3DGS 点云 → 全局占用栅格 (offline 预建)

读取场景的 3dgs.ply, 按透明度过滤后体素化, 输出与 ego-planner 同约定的占用栅格:
  {scene}_occgrid.bin   占用位 (uint8, 0/1; C-order 线性下标 = x*ny*nz + y*nz + z)
  {scene}_occgrid.json  元数据 (resolution / origin / dims / 过滤参数 ...)

可选产物:
  {scene}_occgrid.pcd          占用体素中心点云 (给 PCL 系规划器直接加载)
  {scene}_occgrid_debug.png    占用体素 3D 散点图 (按高度着色, 验证去噪)

约定:
  - 存"原始"占用 (不膨胀)。膨胀系数 (= ego-planner 的 obstacles_inflation) 由下游
    消费者自行应用, 保持单一真源。
  - 栅格线性下标布局与 ego-planner GridMap::toAddress 一致, 便于 C++ 侧直接读取。

用法:
  python3 gridmap_builder.py --scene-path <scene_dir> [--viz] [--pcd] [--overwrite]
"""

import argparse
import json
import os

import numpy as np
from plyfile import PlyData


def load_gs_points(ply_file, opacity_thr):
    # 读 3dgs.ply 的高斯中心 (x,y,z) + 透明度, 按透明度过滤掉低透明度浮点
    # opacity 字段是 logit, 需过 sigmoid (与渲染器一致)

    plydata = PlyData.read(ply_file)
    v = plydata["vertex"].data
    names = v.dtype.names

    xyz = np.stack(
        [
            v["x"].astype(np.float64),
            v["y"].astype(np.float64),
            v["z"].astype(np.float64),
        ],
        axis=1,
    )

    if "opacity" in names:
        opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))  # sigmoid
        keep = opacity > opacity_thr
        xyz = xyz[keep]
        print(f"透明度过滤: {len(v)} → {len(xyz)} 点 (opacity > {opacity_thr})")
    else:
        print("警告: ply 无 opacity 字段, 跳过透明度过滤")

    return xyz


def robust_bounds(xyz, pct):
    # 用百分位剔除极端浮点, 得到稳健的场景边界 (lo, hi)
    lo = np.percentile(xyz, pct, axis=0)
    hi = np.percentile(xyz, 100.0 - pct, axis=0)
    return lo, hi


def build_grid(xyz, resolution, min_pts, lo, hi):
    # 体素化: 每格点数 >= min_pts 即占用
    # 返回 (occ bool[nx,ny,nz], origin[3], dims[3])

    origin = np.floor(lo / resolution) * resolution
    dims = np.ceil((hi - origin) / resolution).astype(int) + 1
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])

    idx = np.floor((xyz - origin) / resolution).astype(np.int64)
    in_bound = np.all((idx >= 0) & (idx < np.array([nx, ny, nz])), axis=1)
    idx = idx[in_bound]

    lin = idx[:, 0] * (ny * nz) + idx[:, 1] * nz + idx[:, 2]
    counts = np.bincount(lin, minlength=nx * ny * nz)
    occ = (counts >= min_pts).reshape(nx, ny, nz)

    return occ, origin, (nx, ny, nz)


def write_grid(occ, origin, dims, resolution, meta_extra, out_base):
    # 写 .bin (uint8, C-order) + .json (元数据)

    bin_path = out_base + ".bin"
    json_path = out_base + ".json"

    np.ascontiguousarray(occ, dtype=np.uint8).tofile(bin_path)

    meta = {
        "resolution": float(resolution),
        "origin": [float(origin[0]), float(origin[1]), float(origin[2])],
        "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
        "layout": "linear = x*ny*nz + y*nz + z (C-order, 同 ego-planner toAddress)",
        "dtype": "uint8",
        "value": "1=occupied, 0=free (原始占用, 未膨胀)",
        "num_occupied": int(occ.sum()),
        **meta_extra,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return bin_path, json_path


def write_pcd(occ, origin, resolution, pcd_path):
    # 占用体素中心 → ASCII PCD (给 PCL 系规划器)

    ijk = np.argwhere(occ)
    centers = origin + (ijk + 0.5) * resolution
    n = len(centers)

    header = (
        "# .PCD v0.7 - Point Cloud Data\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA ascii\n"
    )
    with open(pcd_path, "w") as f:
        f.write(header)
        np.savetxt(f, centers, fmt="%.4f")

    return pcd_path


def plot_debug_3d(occ, origin, dims, resolution, png_path):
    # 占用体素中心 3D 散点, 按高度着色 (验证去噪与整体结构)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (注册 3d 投影)

    ijk = np.argwhere(occ)
    centers = origin + (ijk + 0.5) * resolution

    fig = plt.figure(figsize=(14, 12))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        c=centers[:, 2],
        cmap="viridis",
        s=2,
        marker="s",
    )
    fig.colorbar(sc, ax=ax, shrink=0.5, label="Z (m)")

    nx, ny, nz = dims
    ax.set_box_aspect((nx, ny, nz))  # 按真实比例显示
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(os.path.basename(png_path))
    ax.view_init(elev=30, azim=-60)
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return png_path


def main():
    parser = argparse.ArgumentParser(description="3DGS 点云 → 全局占用栅格预建工具")
    parser.add_argument("--scene-path", required=True, help="场景目录 (含 3dgs.ply)")
    parser.add_argument("--ply-name", default="3dgs.ply", help="点云文件名")
    parser.add_argument("--resolution", type=float, default=0.1, help="栅格分辨率 (m), 对齐 planner")
    parser.add_argument("--opacity-thr", type=float, default=0.3, help="透明度过滤阈值")
    parser.add_argument("--min-pts", type=int, default=3, help="体素占用所需最少点数")
    parser.add_argument("--bounds-pct", type=float, default=0.1, help="边界百分位裁剪 (剔除极端浮点)")
    parser.add_argument("--viz", action="store_true", help="输出 3D 占用散点图")
    parser.add_argument("--pcd", action="store_true", help="额外输出占用体素中心点云")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在产物")
    args = parser.parse_args()

    scene_path = args.scene_path
    scene_name = os.path.basename(os.path.normpath(scene_path))
    ply_file = os.path.join(scene_path, args.ply_name)
    out_base = os.path.join(scene_path, f"{scene_name}_occgrid")

    if not os.path.exists(ply_file):
        print(f"错误: 点云不存在: {ply_file}")
        return
    if not args.overwrite and os.path.exists(out_base + ".bin"):
        print(f"已存在 (用 --overwrite 覆盖): {out_base}.bin")
        return

    # 1. 加载 + 过滤
    print(f"正在加载点云: {ply_file}")
    xyz = load_gs_points(ply_file, args.opacity_thr)
    if len(xyz) == 0:
        print("错误: 过滤后无点, 请调低 --opacity-thr")
        return

    # 2. 稳健边界 + 体素化
    lo, hi = robust_bounds(xyz, args.bounds_pct)
    occ, origin, dims = build_grid(xyz, args.resolution, args.min_pts, lo, hi)
    nx, ny, nz = dims
    print(f"栅格: dims={dims}, res={args.resolution}m, 占用格 {int(occ.sum())}/{nx * ny * nz}")
    print(
        f"边界: origin={np.round(origin, 3).tolist()}, "
        f"size={np.round(np.array(dims) * args.resolution, 2).tolist()} m"
    )

    # 3. 写产物
    bin_path, json_path = write_grid(
        occ,
        origin,
        dims,
        args.resolution,
        {
            "source_ply": args.ply_name,
            "opacity_thr": args.opacity_thr,
            "min_pts": args.min_pts,
            "bounds_pct": args.bounds_pct,
        },
        out_base,
    )
    print(f"已写出: {bin_path}")
    print(f"已写出: {json_path}")

    if args.pcd:
        pcd_path = write_pcd(occ, origin, args.resolution, out_base + ".pcd")
        print(f"已写出: {pcd_path}")

    if args.viz:
        png_path = plot_debug_3d(occ, origin, dims, args.resolution, out_base + "_debug.png")
        print(f"已写出: {png_path}")


if __name__ == "__main__":
    main()
