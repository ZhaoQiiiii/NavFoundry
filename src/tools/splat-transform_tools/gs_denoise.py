#!/usr/bin/env python3

import argparse
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

_PLY_NP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def parse_header(f):
    """读 PLY 头, 返回 (header_lines, vertex_count, props)。
    props: [(属性名, ply类型), ...] 按出现顺序。要求 binary_little_endian。"""
    if f.readline().strip() != b"ply":
        raise ValueError("不是 PLY 文件 (缺少 'ply' 魔数)")

    header_lines = [b"ply"]
    fmt = None
    vertex_count = None
    props = []

    while True:
        line = f.readline()
        if not line:
            raise ValueError("PLY 头未见 end_header 就结束了")
        header_lines.append(line.rstrip(b"\n"))
        tok = line.split()
        if not tok:
            continue
        key = tok[0]
        if key == b"format":
            fmt = tok[1]
        elif key == b"element" and tok[1] == b"vertex":
            vertex_count = int(tok[2])
        elif key == b"property":
            if tok[1] == b"list":
                raise ValueError("不支持 list 属性 (3DGS PLY 不应出现)")
            ptype = tok[1].decode()
            if ptype not in _PLY_NP:
                raise ValueError(f"未知属性类型: {ptype}")
            props.append((tok[2].decode(), ptype))
        elif key == b"end_header":
            break

    if fmt != b"binary_little_endian":
        raise ValueError(f"仅支持 binary_little_endian, 实为: {fmt}")
    if vertex_count is None:
        raise ValueError("PLY 头缺少 element vertex")
    names = {n for n, _ in props}
    for s in ("scale_0", "scale_1", "scale_2"):
        if s not in names:
            raise ValueError(f"PLY 缺少 '{s}' 属性 (非 3DGS PLY?)")

    return header_lines, vertex_count, props


def denoise(src_path, out_path, max_size, min_opacity, sor_neighbors, sor_std_ratio):
    """三重去噪: 巨型高斯(scale) + 透明高斯(opacity) + 统计离群(SOR)。
    保留顶点的原始字节逐位不变。返回统计 dict。"""
    with open(src_path, "rb") as f:
        header_lines, n, props = parse_header(f)
        body = f.read()

    # 属性无 padding (逐个紧邻) -> 打包结构化 dtype 与二进制布局逐字节对齐
    dt = np.dtype([(name, "<" + _PLY_NP[t]) for name, t in props])
    if len(body) != n * dt.itemsize:
        raise ValueError(f"PLY 数据长度不符: 期望 {n * dt.itemsize}, 实得 {len(body)}")
    arr = np.frombuffer(body, dtype=dt)

    # --- 过滤 1: 巨型高斯 (最大轴 exp(scale) > max_size), log 域比较 ---
    log_scale = np.maximum(np.maximum(arr["scale_0"], arr["scale_1"]), arr["scale_2"])
    scale_keep = log_scale <= math.log(max_size)

    # --- 过滤 2: 透明高斯 (sigmoid(opacity) < min_opacity) ---
    if min_opacity > 0 and "opacity" in arr.dtype.names:
        alpha = 1.0 / (1.0 + np.exp(-arr["opacity"].astype(np.float64)))
        op_keep = alpha >= min_opacity
    else:
        op_keep = np.ones(n, dtype=bool)

    # --- 过滤 3: 统计离群 (k近邻平均距离 > 全局均值 + std_ratio*标准差) ---
    if sor_std_ratio > 0 and n > sor_neighbors + 1:
        xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
        tree = cKDTree(xyz)
        dist, _ = tree.query(xyz, k=sor_neighbors + 1)  # 第0列是自身(距离0)
        mean_d = dist[:, 1:].mean(axis=1)
        thr = mean_d.mean() + sor_std_ratio * mean_d.std()
        sor_keep = mean_d <= thr
    else:
        sor_keep = np.ones(n, dtype=bool)

    keep = scale_keep & op_keep & sor_keep
    n_kept = int(keep.sum())

    stats = {
        "n": n,
        "n_kept": n_kept,
        "rm_scale": int((~scale_keep).sum()),
        "rm_opacity": int((~op_keep).sum()),
        "rm_sor": int((~sor_keep).sum()),
        "size_before": float(np.exp(log_scale.max())),
        "size_after": float(np.exp(log_scale[keep].max())) if n_kept else 0.0,
    }

    if n_kept == n:
        return stats

    # 写出: 头 (更新 vertex 数) + 保留顶点 (bool 索引拷贝, 字节逐位不变)
    new_header = [b"element vertex %d" % n_kept if ln.startswith(b"element vertex") else ln for ln in header_lines]
    with open(out_path, "wb") as f:
        f.write(b"\n".join(new_header) + b"\n")  # new_header 末尾即 end_header
        arr[keep].tofile(f)

    return stats


def main():
    ap = argparse.ArgumentParser(description="3DGS PLY 去噪 (体素化前处理): scale + 透明度 + 统计滤波")
    ap.add_argument("--scene-path", required=True, help="场景目录 (含 PLY)")
    ap.add_argument("--ply-name", default="3dgs.ply", help="PLY 文件名, 默认 3dgs.ply")
    ap.add_argument("--max-size", type=float, default=3.0, help="高斯最大轴尺寸 exp(scale) 上限 (m), 默认 3.0")
    ap.add_argument("--min-opacity", type=float, default=0.1, help="不透明度下限 sigmoid(opacity), 默认 0.1, 0=禁用")
    ap.add_argument("--sor-neighbors", type=int, default=20, help="SOR 近邻数 k, 默认 20")
    ap.add_argument("--sor-std-ratio", type=float, default=2.0, help="SOR 标准差倍率, 默认 2.0, <=0=禁用")
    args = ap.parse_args()

    scene = os.path.basename(os.path.normpath(args.scene_path))
    ply_path = os.path.join(args.scene_path, args.ply_name)
    base, ext = os.path.splitext(args.ply_name)
    out_name = base + "_denoised" + ext
    out_path = os.path.join(args.scene_path, out_name)
    tmp_path = os.path.join(args.scene_path, "." + base + ".denoise.tmp")

    if not os.path.isfile(ply_path):
        print(f"[{scene}] 去噪: 错误 — PLY 不存在: {ply_path}", file=sys.stderr)
        sys.exit(1)

    # 幂等: 已生成 3dgs_denoised.ply 则跳过
    if os.path.lexists(out_path):
        print(f"[{scene}] 去噪: 跳过 (已处理)")
        return

    st = denoise(
        ply_path,
        tmp_path,
        args.max_size,
        args.min_opacity,
        args.sor_neighbors,
        args.sor_std_ratio,
    )
    removed = st["n"] - st["n_kept"]

    if removed == 0:
        os.symlink(args.ply_name, out_path)
        print(f"[{scene}] 去噪: 无离群点 (最大 {st['size_before']:.2f}m ≤ {args.max_size}m), 软链 → {out_name}")
        return

    # 原文件保持不变, 清洗结果落 3dgs_denoised.ply
    os.replace(tmp_path, out_path)
    print(
        f"[{scene}] 去噪: 移除 {removed}/{st['n']} "
        f"(scale {st['rm_scale']}, opacity {st['rm_opacity']}, sor {st['rm_sor']}), "
        f"保留 {st['n_kept']}, 最大尺寸 {st['size_before']:.1f}m → {st['size_after']:.2f}m → {out_name}"
    )


if __name__ == "__main__":
    main()
