#!/usr/bin/env python3
"""把 collision GLB 的表面采样成固定导航 PCD（x y z intensity）。

正式预处理只输出 SCENE_DIR/output/mesh_surface.pcd。GLB 来自
splat-transform 的 collision mesh，其几何相对世界帧呈 (x, y) 翻转；
frame=splat-transform 时应用 diag(-1, -1, 1, 1)，world 供已对齐的
离线参考几何使用。
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

ALGORITHM = "mesh_surface_barycentric_v1"
SCHEMA = "zero-foundry/mesh-surface-meta-v1"
DEDUP_METERS = 0.01
CHUNK_TRIANGLES = 20000
FRAMES = ("splat-transform", "world")
SPLAT_TO_WORLD = np.diag([-1.0, -1.0, 1.0, 1.0])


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


def load_world_mesh(path, frame):
    """加载 GLB，展开全部节点/实例变换，再对齐到目标帧。"""
    if frame not in FRAMES:
        raise ValueError(f"未知 frame: {frame!r}")
    mesh_path = Path(path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f"mesh 不存在: {mesh_path}")

    try:
        loaded = trimesh.load(mesh_path, force="scene", process=False)
    except Exception as exc:  # trimesh 的解析异常类型很杂
        raise ValueError(f"无法读取 mesh: {mesh_path}: {exc}") from exc

    if isinstance(loaded, trimesh.Trimesh):
        parts = [loaded.copy()]
    elif isinstance(loaded, trimesh.Scene):
        parts = []
        for node in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node]
            geom = loaded.geometry.get(geom_name)
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            part = geom.copy()
            part.apply_transform(transform)
            parts.append(part)
    else:
        raise ValueError(f"不支持的 mesh 类型: {type(loaded).__name__}")

    if not parts:
        raise ValueError(f"mesh 为空: {mesh_path}")
    mesh = trimesh.util.concatenate(parts)

    if frame == "splat-transform":
        mesh.apply_transform(SPLAT_TO_WORLD)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"mesh 为空: {mesh_path}")
    if not np.isfinite(vertices).all():
        raise ValueError(f"mesh 含非有限坐标: {mesh_path}")
    return mesh


def _subdivide_triangles(triangles, spacing):
    """按最长边把三角形细分为重心坐标网格，返回 float64[N,3]。"""
    edges = np.stack(
        [triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 1], triangles[:, 0] - triangles[:, 2]],
        axis=1,
    )
    longest = np.linalg.norm(edges, axis=2).max(axis=1)
    subdivisions = np.ceil(longest / spacing).astype(np.int64)
    np.clip(subdivisions, 1, None, out=subdivisions)

    sampled = []
    for n in np.unique(subdivisions):
        group = triangles[subdivisions == n]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        i = i[keep]
        j = j[keep]
        k = n - i - j
        barycentric = np.stack([i, j, k], axis=1).astype(np.float64) / float(n)
        points = np.einsum("pk,mkj->pmj", barycentric, group).reshape(-1, 3)
        sampled.append(points)
    return np.concatenate(sampled, axis=0)


def sample_surface(mesh, spacing, seed=0):
    """对 mesh 每个有效三角形做重心网格采样，按 1 cm 网格去重。"""
    spacing = float(spacing)
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"spacing 必须为正有限值: {spacing}")
    if int(seed) != seed or seed < 0:
        raise ValueError(f"seed 必须为非负整数: {seed}")
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError("mesh 为空")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError("mesh 含非有限坐标")

    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1) * 0.5
    valid = np.isfinite(areas) & (areas > 0.0)
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) == 0:
        raise ValueError("mesh 没有有效三角形")

    rng = np.random.default_rng(int(seed))
    order = valid_indices[rng.permutation(len(valid_indices))]

    sampled = []
    for start in range(0, len(order), CHUNK_TRIANGLES):
        chunk = triangles[order[start : start + CHUNK_TRIANGLES]]
        sampled.append(_subdivide_triangles(chunk, spacing))
    points = np.concatenate(sampled, axis=0)

    keys = np.floor(points / DEDUP_METERS).astype(np.int64)
    structured = keys.view([("x", np.int64), ("y", np.int64), ("z", np.int64)]).ravel()
    _, first = np.unique(structured, return_index=True)
    first.sort()
    return points[first].astype(np.float32)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dependency_versions():
    versions = {"numpy": np.__version__, "trimesh": trimesh.__version__}
    try:
        versions["scipy"] = importlib.metadata.version("scipy")
    except importlib.metadata.PackageNotFoundError:
        pass
    return versions


def _meta_path(out_path):
    return out_path.with_suffix(".meta.json")


def _pcd_payload_matches(path, point_count):
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return False
    marker = b"DATA binary\n"
    index = raw.find(marker)
    if index < 0:
        return False
    return len(raw) - (index + len(marker)) == int(point_count) * 16


def _cache_matches(meta, mesh_digest, frame, spacing, seed, out_path):
    if not isinstance(meta, dict) or meta.get("schema") != SCHEMA:
        return False
    if meta.get("algorithm") != ALGORITHM:
        return False
    if meta.get("mesh_sha256") != mesh_digest:
        return False
    if meta.get("frame") != frame:
        return False
    try:
        if float(meta.get("spacing", -1.0)) != float(spacing):
            return False
        if int(meta.get("seed", -1)) != int(seed):
            return False
        if float(meta.get("dedup_meters", -1.0)) != DEDUP_METERS:
            return False
        return _pcd_payload_matches(out_path, meta.get("point_count", -1))
    except (TypeError, ValueError):
        return False


def _write_atomic(path, writer):
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp = Path(temp_name)
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def convert(mesh_path, out_path, frame, spacing, seed=0):
    """转换并写 PCD + metadata；输入与参数未变时复用已有完整输出。"""
    mesh_path = Path(mesh_path)
    out_path = Path(out_path)
    frame = str(frame)
    spacing = float(spacing)
    seed = int(seed)

    if frame not in FRAMES:
        raise ValueError(f"未知 frame: {frame!r}")
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"spacing 必须为正有限值: {spacing}")
    if int(seed) != seed or seed < 0:
        raise ValueError(f"seed 必须为非负整数: {seed}")
    if not mesh_path.is_file():
        raise FileNotFoundError(f"mesh 不存在: {mesh_path}")

    mesh_digest = _sha256(mesh_path)
    meta_path = _meta_path(out_path)
    if out_path.is_file() and meta_path.is_file():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
        if _cache_matches(existing, mesh_digest, frame, spacing, seed, out_path):
            return {"cached": True, "point_count": int(existing["point_count"]), "out": str(out_path)}

    mesh = load_world_mesh(mesh_path, frame)
    points = sample_surface(mesh, spacing, seed)
    if len(points) == 0:
        raise ValueError("mesh 采样为空")

    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1) * 0.5

    bounds = {
        "min": np.round(points.min(axis=0).astype(np.float64), 6).tolist(),
        "max": np.round(points.max(axis=0).astype(np.float64), 6).tolist(),
    }
    meta = {
        "schema": SCHEMA,
        "algorithm": ALGORITHM,
        "mesh_path": str(mesh_path.resolve()),
        "mesh_sha256": mesh_digest,
        "frame": frame,
        "transform": SPLAT_TO_WORLD.tolist() if frame == "splat-transform" else np.eye(4).tolist(),
        "spacing": spacing,
        "dedup_meters": DEDUP_METERS,
        "seed": seed,
        "point_count": int(len(points)),
        "bounds": bounds,
        "dependencies": _dependency_versions(),
        "audit": {
            "faces_total": int(len(mesh.faces)),
            "faces_skipped_zero_area": int(np.count_nonzero(~(areas > 0.0))),
            "vertices_total": int(len(mesh.vertices)),
            "points_after_dedup": int(len(points)),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(
        out_path,
        lambda temp: write_pcd(temp, points, np.zeros(len(points), dtype=np.float32)),
    )
    _write_atomic(
        meta_path,
        lambda temp: temp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"),
    )
    return {"cached": False, "point_count": int(len(points)), "out": str(out_path)}


def main():
    parser = argparse.ArgumentParser(description="collision GLB -> mesh_surface PCD")
    parser.add_argument("--mesh", required=True, help="输入 GLB")
    parser.add_argument("--out", required=True, help="输出 PCD")
    parser.add_argument("--frame", choices=FRAMES, default="splat-transform")
    parser.add_argument("--spacing", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    result = convert(args.mesh, args.out, args.frame, args.spacing, args.seed)
    state = "复用" if result["cached"] else "生成"
    print(f"[mesh_to_pcd] {state} {result['out']} ({result['point_count']} 点)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
