#!/usr/bin/env python3
"""
voxel_octree.py — splat-transform 稀疏体素八叉树 → 稠密占据栅格 (.occ)

方案 B 的唯一解码器：把 splat-transform 生成的 .voxel.json + .voxel.bin
(Laine-Karras 稀疏体素八叉树) 解码并归并降采样为稠密 .occ 占据栅格。
gcopter 与 targets_generator 共读同一份 .occ，从而结构性保证障碍模型一致。

坐标帧：splat-transform 体素化会把几何绕 Z 轴旋转 180° ((x,y,z)->(-x,-y,z))。
解码时会旋回世界帧，使 .occ 与 3dgs.ply / labels.json / gsplat 渲染器同帧
(详见 decode_to_occ 末尾)。

纯标准库实现 (无 numpy)，可直接在宿主机运行，无需容器。

.occ 格式 (小端):
    Header 44B = dims[3] int32 + origin[3] float64 + resolution float64
    Data       = uint8[dims[0]*dims[1]*dims[2]], C-order (x 最外, z 最内)
                 1=占据, 0=自由

八叉树格式 (splat-transform, NVIDIA ESVO / Laine-Karras):
    .voxel.bin = nodes[] (uint32) 紧跟 leafData[] (uint32), 均小端
    每个节点 1 个 uint32:
      - 内部节点: (childMask<<24) | childBase
          高 8 位 = 8 个 octant 存在掩码; 低 24 位 = 首个子节点在 nodes[] 下标,
          子节点按 octant 顺序连续存放
      - 实心叶 SOLID (0xFF000000): 覆盖立方体全部占据 (可出现在任意层)
      - 混合叶 (仅 treeDepth 层): 低 24 位 = leafData 下标, 取 (lo,hi) 两个
          uint32 组成 4x4x4=64 体素位掩码
    octant 位序: oct = (x&1) | (y&1)<<1 | (z&1)<<2
    叶内体素位序: bit = (x&3) | (y&3)<<2 | (z&3)<<4, lo=bit0-31, hi=bit32-63

用法:
    voxel_octree.py --scene-path <场景目录> [--resolution 0.1] [--base 3dgs] [--inflate-radius 0.3]

同时产出预膨胀图 <base>_inflated.occ (与 <base>.occ 共享 origin/dims/resolution)，
供 gcopter 与 targets_generator 共用同一膨胀障碍模型。
"""

import argparse
import json
import math
import os
import struct
import sys

SOLID_LEAF_MARKER = 0xFF000000


def load_octree(json_path, bin_path):
    """读取 .voxel.json + .voxel.bin，返回 (meta, nodes, leaf)。"""
    with open(json_path, "r") as f:
        meta = json.load(f)

    node_count = int(meta["nodeCount"])
    leaf_count = int(meta["leafDataCount"])

    if node_count == 0:
        raise ValueError("八叉树为空 (nodeCount=0) — 体素化未产出, 请删除 .voxel.json/.bin 重跑体素化")

    with open(bin_path, "rb") as f:
        raw = f.read()

    total = node_count + leaf_count
    if len(raw) < total * 4:
        raise ValueError(
            f".voxel.bin 过短: 期望 {total} words, 实得 {len(raw) // 4}"
        )

    words = struct.unpack_from(f"<{total}I", raw, 0)
    nodes = words[:node_count]
    leaf = words[node_count:total]
    return meta, nodes, leaf


def decode_to_occ(meta, nodes, leaf, resolution):
    """
    遍历八叉树，按 resolution 栅格化为稠密占据 bytearray。
    返回 (occ_bytes, origin, dims)。
    occ 为 C-order (x 最外, z 最内): idx = (i*NY + j)*NZ + k, 1=占据。
    """
    gmin = [float(v) for v in meta["gridBounds"]["min"]]
    gmax = [float(v) for v in meta["gridBounds"]["max"]]
    native_res = float(meta["voxelResolution"])
    tree_depth = int(meta["treeDepth"])
    leaf_count = len(leaf)

    nx = int(math.ceil((gmax[0] - gmin[0]) / resolution))
    ny = int(math.ceil((gmax[1] - gmin[1]) / resolution))
    nz = int(math.ceil((gmax[2] - gmin[2]) / resolution))
    occ = bytearray(nx * ny * nz)

    inv_res = 1.0 / resolution
    g0, g1, g2 = gmin[0], gmin[1], gmin[2]
    one = b"\x01"

    # 显式栈 DFS: (node_idx, depth, ox, oy, oz)
    stack = [(0, 0, 0, 0, 0)]
    while stack:
        ni, depth, ox, oy, oz = stack.pop()
        w = nodes[ni]
        side = 4 << (tree_depth - depth)  # 该节点每轴覆盖的原生体素数

        if w == SOLID_LEAF_MARKER:
            # 实心立方体: 世界范围 [origin, origin+side*native_res) → 目标格区间置位
            # 保留 gmin 往返以与参考输出浮点一致 (边界舍入敏感)
            i0 = max(int((g0 + ox * native_res - g0) * inv_res), 0)
            j0 = max(int((g1 + oy * native_res - g1) * inv_res), 0)
            k0 = max(int((g2 + oz * native_res - g2) * inv_res), 0)
            i1 = min(int(math.ceil((g0 + (ox + side) * native_res - g0) * inv_res)), nx)
            j1 = min(int(math.ceil((g1 + (oy + side) * native_res - g1) * inv_res)), ny)
            k1 = min(int(math.ceil((g2 + (oz + side) * native_res - g2) * inv_res)), nz)
            if i1 > i0 and j1 > j0 and k1 > k0:
                run = one * (k1 - k0)  # z 连续行, 切片赋值 (C 级 memset)
                for i in range(i0, i1):
                    row_base = i * ny * nz
                    for j in range(j0, j1):
                        p = row_base + j * nz + k0
                        occ[p : p + (k1 - k0)] = run
            continue

        if depth == tree_depth:
            # 混合叶: 低 24 位为 leafData 下标, 取 (lo,hi) 64-bit 位掩码
            li = (w & 0x00FFFFFF) * 2
            if li + 1 >= leaf_count:
                raise ValueError("leafData 下标越界，.voxel.bin 可能损坏")
            mask = leaf[li] | (leaf[li + 1] << 32)
            # 仅遍历置位的 bit: m & -m 取最低置位
            while mask:
                bit = (mask & -mask).bit_length() - 1
                mask &= mask - 1
                lx = bit & 3
                ly = (bit >> 2) & 3
                lz = (bit >> 4) & 3
                wx = g0 + (ox + lx + 0.5) * native_res
                wy = g1 + (oy + ly + 0.5) * native_res
                wz = g2 + (oz + lz + 0.5) * native_res
                i = int((wx - g0) * inv_res)
                j = int((wy - g1) * inv_res)
                k = int((wz - g2) * inv_res)
                if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz:
                    occ[(i * ny + j) * nz + k] = 1
            continue

        # 内部节点: 高 8 位 childMask + 低 24 位 childBase
        child_mask = w >> 24
        child_base = w & 0x00FFFFFF
        cs = side >> 1
        cnt = 0
        for oct in range(8):
            if not (child_mask >> oct) & 1:
                continue
            stack.append(
                (
                    child_base + cnt,
                    depth + 1,
                    ox + (oct & 1) * cs,
                    oy + ((oct >> 1) & 1) * cs,
                    oz + ((oct >> 2) & 1) * cs,
                )
            )
            cnt += 1

    # --- 坐标系对齐: 旋回世界帧 ---
    # splat-transform 体素化会把几何绕 Z 轴旋转 180°: 其八叉树/gridBounds 相对
    # 3dgs.ply 与 labels.json 呈 (x, y, z) -> (-x, -y, z)。若直接输出, .occ (planner/
    # 目标点用) 会与点云、标签、gsplat 渲染器差 180°。此处旋回世界帧, 使 .occ 与三者
    # 同帧 (等价于旧 gridmap_builder 直接体素化的行为)。
    # 旋转 180°: 沿 x、y 两轴翻转数组 (z 不变), origin 相应重算。
    occ_w = bytearray(nx * ny * nz)
    for i in range(nx):
        si = nx - 1 - i
        for j in range(ny):
            src = (si * ny + (ny - 1 - j)) * nz
            dst = (i * ny + j) * nz
            occ_w[dst : dst + nz] = occ[src : src + nz]
    origin = [-(gmin[0] + nx * resolution), -(gmin[1] + ny * resolution), gmin[2]]

    return occ_w, origin, (nx, ny, nz)


def dilate_occ(occ, dims, radius, resolution):
    """
    对占据栅格做 3D 立方体膨胀 (切比雪夫距离)，返回新的 bytearray。
    与 gcopter voxel_map.dilate(r) 完全一致 (26 邻域迭代 r 次 = 半径 r 的立方体)。
    产出的 <base>_inflated.occ 被 gcopter (采集时 DilateRadius=0, 直接加载不再增长) 与
    targets_generator (直接读取, 不再自行膨胀) 共读，三方使用同一膨胀障碍模型。
    """
    r = int(math.ceil(radius / resolution))
    out = bytearray(occ)
    if r <= 0:
        return out

    nx, ny, nz = dims
    ny_nz = ny * nz

    # 前沿 BFS: 每轮把已占据/已膨胀的前沿向 26 邻域扩散一格，共 r 轮
    frontier = [idx for idx in range(len(occ)) if occ[idx]]
    for _ in range(r):
        nxt = []
        for idx in frontier:
            i = idx // ny_nz
            rem = idx - i * ny_nz
            j = rem // nz
            k = rem - j * nz
            for ii in range(max(i - 1, 0), min(i + 2, nx)):
                for jj in range(max(j - 1, 0), min(j + 2, ny)):
                    base = (ii * ny + jj) * nz
                    for kk in range(max(k - 1, 0), min(k + 2, nz)):
                        nidx = base + kk
                        if out[nidx] == 0:
                            out[nidx] = 1
                            nxt.append(nidx)
        frontier = nxt
    return out


def write_occ(occ, origin, resolution, dims, occ_path):
    """写标准 .occ: 44B header + uint8 C-order 数据。"""
    with open(occ_path, "wb") as f:
        f.write(struct.pack("<3i", dims[0], dims[1], dims[2]))
        f.write(struct.pack("<3d", float(origin[0]), float(origin[1]), float(origin[2])))
        f.write(struct.pack("<d", float(resolution)))
        f.write(bytes(occ))


def convert(scene_path, resolution=0.1, base="3dgs", inflate_radius=0.3):
    """场景目录内: 3dgs.voxel.json/bin → 3dgs.occ + 3dgs_inflated.occ。返回 occ_path。"""
    json_path = os.path.join(scene_path, f"{base}.voxel.json")
    bin_path = os.path.join(scene_path, f"{base}.voxel.bin")
    occ_path = os.path.join(scene_path, f"{base}.occ")
    inflated_path = os.path.join(scene_path, f"{base}_inflated.occ")

    if not os.path.exists(json_path) or not os.path.exists(bin_path):
        raise FileNotFoundError(f"八叉树文件缺失: {json_path} / {bin_path}")

    scene = os.path.basename(os.path.normpath(scene_path))
    meta, nodes, leaf = load_octree(json_path, bin_path)
    occ, origin, dims = decode_to_occ(meta, nodes, leaf, resolution)

    write_occ(occ, origin, resolution, dims, occ_path)

    # 预膨胀图: 与 gcopter / targets_generator 共用的唯一膨胀障碍模型 (半径由 preprocess 单一传入)
    # 与 3dgs.occ 共享同一 origin/dims/resolution，从而两个消费者使用严格一致的体素栅格。
    occ_inf = dilate_occ(occ, dims, inflate_radius, resolution)
    write_occ(occ_inf, origin, resolution, dims, inflated_path)

    occupied = sum(occ)
    total = len(occ)
    occ_inf_n = sum(occ_inf)
    print(
        f"[{scene}] 建图: {base}.occ dims={dims}, res={resolution}m, "
        f"origin=({origin[0]:.2f},{origin[1]:.2f},{origin[2]:.2f}), "
        f"占据 {occupied}/{total} ({100.0 * occupied / total:.1f}%); "
        f"{base}_inflated.occ 膨胀 {inflate_radius}m → 占据 {occ_inf_n}/{total} ({100.0 * occ_inf_n / total:.1f}%)"
    )
    return occ_path


def main():
    parser = argparse.ArgumentParser(
        description="splat-transform 八叉树 → 稠密占据栅格 (.occ)"
    )
    parser.add_argument("--scene-path", required=True, help="场景目录")
    parser.add_argument("--resolution", type=float, default=0.1, help="占据栅格分辨率 (m), 默认 0.1")
    parser.add_argument("--base", default="3dgs", help="文件基名, 默认 3dgs")
    parser.add_argument("--inflate-radius", type=float, default=0.3, help="预膨胀图膨胀半径 (m), 默认 0.3")
    args = parser.parse_args()

    scene = os.path.basename(os.path.normpath(args.scene_path))
    try:
        convert(args.scene_path, args.resolution, args.base, args.inflate_radius)
    except Exception as e:
        print(f"[{scene}] 建图: 错误 — {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
