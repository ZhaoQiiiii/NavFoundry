#!/usr/bin/env python3
"""USD Collision Mesh → 二进制 PLY 转换工具

将 {scene}_collision.usd 转换为 {scene}_collision.ply（labels.json 坐标系）。

注意: 不对 X/Y 取反 —— 实测原始 USD 帧与 labels.json 直接对齐。
      (原 nav_targets_generator.generate_trimesh 的 X/Y 取反会产生镜像帧，已废弃)

用法:
  python3 usd_to_ply.py <scene_path>           # 单场景
  python3 usd_to_ply.py <dataset_path>         # 批量 (含多个场景子目录)
  python3 usd_to_ply.py <path> --overwrite     # 覆盖已存在的 ply
"""

import argparse
import json
import os
import sys

import numpy as np
import trimesh
from pxr import Usd, UsdGeom


def usd_to_trimesh(usd_path):
    """加载 USD，应用 world_transform × unit_scale（不取反 X/Y），合并为单一 Trimesh"""
    meshes = []
    stage = Usd.Stage.Open(usd_path, Usd.Stage.LoadAll)
    unit_scale = UsdGeom.GetStageMetersPerUnit(stage)
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue

        world_transform = xform_cache.GetLocalToWorldTransform(prim)
        mat = np.array(world_transform)

        geom = UsdGeom.Mesh(prim)
        pts = geom.GetPointsAttr().Get()
        if not pts:
            continue

        # 坐标变换: 局部 → 世界，乘以单位比例 (注意: 不取反 X/Y)
        local_pts = np.array(pts)
        pts_homo = np.hstack([local_pts, np.ones((local_pts.shape[0], 1))])
        world_pts = (pts_homo @ mat)[:, :3] * unit_scale

        # 面索引处理
        indices = geom.GetFaceVertexIndicesAttr().Get()
        counts = geom.GetFaceVertexCountsAttr().Get()
        if not indices:
            continue
        indices_np = np.array(indices)

        if all(c == 3 for c in counts):  # 全三角形，直接 reshape
            faces = indices_np.reshape(-1, 3)
        else:  # 多边形三角化
            faces = []
            curr = 0
            for c in counts:
                for i in range(1, c - 1):
                    faces.append(
                        [indices_np[curr], indices_np[curr + i], indices_np[curr + i + 1]]
                    )
                curr += c
            faces = np.array(faces)

        meshes.append(trimesh.Trimesh(vertices=world_pts, faces=faces, process=False))

    if not meshes:
        return trimesh.Trimesh()

    full = meshes[0]
    for m in meshes[1:]:
        full += m
    return full


def check_alignment(mesh, scene_path):
    """对齐自检: 比对 mesh 与 labels.json 的 XY 包围盒重叠情况"""
    labels_file = os.path.join(scene_path, "labels.json")
    if not os.path.exists(labels_file):
        return

    with open(labels_file, "r", encoding="utf-8") as f:
        labels = json.load(f)

    xs, ys = [], []
    for item in labels:
        if "bounding_box" not in item:
            continue
        for p in item["bounding_box"]:
            xs.append(p["x"])
            ys.append(p["y"])
    if not xs:
        return

    mb = mesh.bounds
    lx0, lx1, ly0, ly1 = min(xs), max(xs), min(ys), max(ys)
    overlap_x = min(mb[1, 0], lx1) - max(mb[0, 0], lx0)
    overlap_y = min(mb[1, 1], ly1) - max(mb[0, 1], ly0)

    if overlap_x <= 0 or overlap_y <= 0:
        print("  ⚠ 警告: mesh 与 labels.json 的 XY 包围盒无重叠！可能坐标系不匹配。")
        print(f"    mesh  X[{mb[0,0]:.2f},{mb[1,0]:.2f}] Y[{mb[0,1]:.2f},{mb[1,1]:.2f}]")
        print(f"    label X[{lx0:.2f},{lx1:.2f}] Y[{ly0:.2f},{ly1:.2f}]")
    else:
        print(f"  ✓ 对齐检查通过 (XY 重叠 {overlap_x:.2f}×{overlap_y:.2f} m)")


def convert_scene(scene_path, overwrite=False):
    scene_name = os.path.basename(os.path.normpath(scene_path))
    usd_file = os.path.join(scene_path, f"{scene_name}_collision.usd")
    ply_file = os.path.join(scene_path, f"{scene_name}_collision.ply")

    if not os.path.exists(usd_file):
        print(f"跳过 {scene_name}: 未找到 {usd_file}")
        return False
    if os.path.exists(ply_file) and not overwrite:
        print(f"跳过 {scene_name}: {ply_file} 已存在 (用 --overwrite 覆盖)")
        return False

    print(f"转换 {scene_name} ...")
    mesh = usd_to_trimesh(usd_file)
    if len(mesh.faces) == 0:
        print("  ✗ 失败: mesh 为空")
        return False

    mesh.export(ply_file, file_type="ply", encoding="binary")
    print(f"  ✓ 已写出 {ply_file} ({len(mesh.faces)} 面)")
    check_alignment(mesh, scene_path)
    return True


def main():
    parser = argparse.ArgumentParser(description="USD Collision Mesh → 二进制 PLY")
    parser.add_argument("path", help="场景目录 或 数据集目录")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的 ply")
    args = parser.parse_args()

    path = os.path.normpath(args.path)
    if not os.path.isdir(path):
        print(f"错误: 目录不存在: {path}")
        sys.exit(1)

    # 判断单场景还是数据集: 单场景目录内含 {scene}_collision.usd
    scene_name = os.path.basename(path)
    if os.path.exists(os.path.join(path, f"{scene_name}_collision.usd")):
        convert_scene(path, args.overwrite)
    else:
        subdirs = sorted(
            d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))
        )
        total, ok = 0, 0
        for d in subdirs:
            total += 1
            if convert_scene(os.path.join(path, d), args.overwrite):
                ok += 1
        print(f"\n完成: {ok}/{total} 个场景转换成功")


if __name__ == "__main__":
    main()
