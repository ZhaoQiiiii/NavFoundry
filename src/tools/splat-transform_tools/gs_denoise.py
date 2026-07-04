#!/usr/bin/env python3

import argparse
import math
import os
import struct
import sys

_PLY_SIZES = {
    "char": 1,
    "int8": 1,
    "uchar": 1,
    "uint8": 1,
    "short": 2,
    "int16": 2,
    "ushort": 2,
    "uint16": 2,
    "int": 4,
    "int32": 4,
    "uint": 4,
    "uint32": 4,
    "float": 4,
    "float32": 4,
    "double": 8,
    "float64": 8,
}


def parse_header(f):
    """读 PLY 头, 返回 (header_lines, vertex_count, stride, prop_offsets)。
    prop_offsets: {属性名: 字节偏移}。要求 binary_little_endian。"""
    if f.readline().strip() != b"ply":
        raise ValueError("不是 PLY 文件 (缺少 'ply' 魔数)")

    header_lines = [b"ply"]
    fmt = None
    vertex_count = None
    offsets = {}
    offset = 0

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
            if ptype not in _PLY_SIZES:
                raise ValueError(f"未知属性类型: {ptype}")
            offsets[tok[2].decode()] = offset
            offset += _PLY_SIZES[ptype]
        elif key == b"end_header":
            break

    if fmt != b"binary_little_endian":
        raise ValueError(f"仅支持 binary_little_endian, 实为: {fmt}")
    if vertex_count is None:
        raise ValueError("PLY 头缺少 element vertex")
    for s in ("scale_0", "scale_1", "scale_2"):
        if s not in offsets:
            raise ValueError(f"PLY 缺少 '{s}' 属性 (非 3DGS PLY?)")

    return header_lines, vertex_count, offset, offsets


def denoise(src_path, out_path, max_size):
    with open(src_path, "rb") as f:
        header_lines, n, stride, off = parse_header(f)
        body = f.read()

    if len(body) != n * stride:
        raise ValueError(f"PLY 数据长度不符: 期望 {n * stride}, 实得 {len(body)}")

    # exp(scale) 上界: 超过它则删。max_size 已是米, 转到 log 域比较避免逐点 exp。
    log_thr = math.log(max_size)
    up = struct.Struct("<f").unpack_from
    s0, s1, s2 = off["scale_0"], off["scale_1"], off["scale_2"]

    keep = bytearray(n)
    n_kept = 0
    max_scale_all = float("-inf")  # 最大 log-scale (全部)
    max_scale_kept = float("-inf")  # 最大 log-scale (保留)
    b = 0
    for i in range(n):
        smax = up(body, b + s0)[0]
        v = up(body, b + s1)[0]
        if v > smax:
            smax = v
        v = up(body, b + s2)[0]
        if v > smax:
            smax = v
        if smax > max_scale_all:
            max_scale_all = smax
        if smax <= log_thr:
            keep[i] = 1
            n_kept += 1
            if smax > max_scale_kept:
                max_scale_kept = smax
        b += stride

    size_before = math.exp(max_scale_all)
    if n_kept == n:
        return n, n, size_before, size_before

    size_after = math.exp(max_scale_kept) if n_kept else 0.0

    # 写出: 头 (更新 vertex 数) + 保留顶点 (按连续段批量写, 高效)
    new_header = [b"element vertex %d" % n_kept if ln.startswith(b"element vertex") else ln for ln in header_lines]
    mv = memoryview(body)
    with open(out_path, "wb") as f:
        f.write(b"\n".join(new_header) + b"\n")  # new_header 末尾即 end_header
        run_start = None
        for i in range(n):
            if keep[i]:
                if run_start is None:
                    run_start = i
            elif run_start is not None:
                f.write(mv[run_start * stride : i * stride])
                run_start = None
        if run_start is not None:
            f.write(mv[run_start * stride : n * stride])

    return n, n_kept, size_before, size_after


def main():
    ap = argparse.ArgumentParser(description="3DGS PLY 巨型高斯去噪 (体素化前处理)")
    ap.add_argument("--scene-path", required=True, help="场景目录 (含 PLY)")
    ap.add_argument("--ply-name", default="3dgs.ply", help="PLY 文件名, 默认 3dgs.ply")
    ap.add_argument("--max-size", type=float, default=3.0, help="高斯最大轴尺寸 exp(scale) 上限 (m), 默认 3.0")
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

    n, n_kept, size0, size1 = denoise(ply_path, tmp_path, args.max_size)
    removed = n - n_kept

    if removed == 0:
        os.symlink(args.ply_name, out_path)
        print(f"[{scene}] 去噪: 无巨型高斯 (最大 {size0:.2f}m ≤ {args.max_size}m), 软链 → {out_name}")
        return

    # 原文件保持不变, 清洗结果落 3dgs_denoised.ply
    os.replace(tmp_path, out_path)
    print(
        f"[{scene}] 去噪: 移除巨型高斯 {removed}/{n} (> {args.max_size}m), "
        f"保留 {n_kept}, 最大尺寸 {size0:.1f}m → {size1:.2f}m → {out_name}"
    )


if __name__ == "__main__":
    main()
