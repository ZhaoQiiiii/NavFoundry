#!/usr/bin/env python3
"""可复现诊断工具：修正旧证据中的距离变换、高度层与出口取样错误。

只读取 SCENE_DIR/output/3dgs.collision.glb，向 --out-dir 写 diagnostic.json
与 masks.npz，不修改生产建域函数、场景文件或历史证据快照。
"""

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import trimesh
from scipy import ndimage

import main as generator_main
import mesh_grid
import utils

DIAGNOSTIC_VERSION = 1
SOURCE_FILES = ("diagnose.py", "mesh_grid.py", "utils.py", "main.py")


def navigation_inside_distance(navigation_mask):
    """每个导航体素到最近非导航体素（数组外按非导航）的格数距离。"""
    navigation_mask = np.asarray(navigation_mask, dtype=bool)
    padded = np.pad(navigation_mask, 1, mode="constant", constant_values=False)
    return ndimage.distance_transform_edt(padded)[1:-1, 1:-1, 1:-1]


def thickest_navigation_point(navigation_mask, origin, resolution, height_range):
    """在高度范围内选内部距离最大的导航体素中心；空集返回 None。"""
    navigation_mask = np.asarray(navigation_mask, dtype=bool)
    if not np.any(navigation_mask):
        return None

    resolution = float(resolution)
    origin = np.asarray(origin, dtype=np.float64)
    dims = navigation_mask.shape
    z_centers = origin[2] + (np.arange(dims[2]) + 0.5) * resolution
    band = (z_centers >= float(height_range[0])) & (z_centers <= float(height_range[1]))
    if not np.any(band):
        return None

    distance = navigation_inside_distance(navigation_mask)
    candidates = distance[:, :, band]
    if not np.any(candidates > 0.0):
        return None

    flat = int(np.argmax(candidates))
    ix, iy, band_index = np.unravel_index(flat, candidates.shape)
    iz = int(np.flatnonzero(band)[band_index])
    return [
        float(origin[0] + (ix + 0.5) * resolution),
        float(origin[1] + (iy + 0.5) * resolution),
        float(z_centers[iz]),
    ]


def horizontal_surface_layers(mesh, resolution):
    """统计所有高度的水平三角形层（不按 z<1 m 过滤）。"""
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"resolution 必须为正有限值: {resolution}")

    triangles = mesh_grid._valid_triangles(mesh)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal_z_ratio = np.abs(normals[:, 2]) / np.linalg.norm(normals, axis=1)
    horizontal = normal_z_ratio >= np.cos(
        np.deg2rad(mesh_grid.HORIZONTAL_MAX_ANGLE_DEG)
    )
    areas = 0.5 * np.linalg.norm(normals, axis=1)
    mean_z = triangles[:, :, 2].mean(axis=1)
    layer_index = np.floor(mean_z / resolution).astype(np.int64)

    layers = []
    for layer in np.unique(layer_index[horizontal]):
        selected = horizontal & (layer_index == layer)
        layers.append(
            {
                "layer": int(layer),
                "z_lower": float(layer * resolution),
                "triangle_count": int(selected.sum()),
                "surface_area_m2": float(areas[selected].sum()),
            }
        )
    layers.sort(key=lambda item: item["layer"])
    return layers


def height_classification(triangles, height_range):
    """按三角形 Z 范围统计低于、高于和跨越端点高度带的数量。"""
    height_low, height_high = float(height_range[0]), float(height_range[1])
    if len(triangles) == 0:
        return {
            "count": 0,
            "z_min": None,
            "z_max": None,
            "below_band": 0,
            "above_band": 0,
            "band_overlap": 0,
            "span_band": 0,
        }

    z_min = triangles[:, :, 2].min(axis=1)
    z_max = triangles[:, :, 2].max(axis=1)
    return {
        "count": int(len(triangles)),
        "z_min": float(z_min.min()),
        "z_max": float(z_max.max()),
        "below_band": int((z_max < height_low).sum()),
        "above_band": int((z_min > height_high).sum()),
        "band_overlap": int(
            ((z_max > height_low + mesh_grid.EPS) & (z_min < height_high - mesh_grid.EPS)).sum()
        ),
        "span_band": int(((z_min < height_low) & (z_max > height_high)).sum()),
    }


def probe_geometry(mesh, xy, half_extent, height_range):
    """以世界 XY 为中心的方形 ROI，取实际穿过 ROI 的三角形并分类。

    ROI 的 Z 范围覆盖整个 mesh，因此按 XY 投影相交选择三角形，不按质心过滤。
    """
    triangles = mesh_grid._valid_triangles(mesh)
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError(f"xy 必须是两个有限数值: {xy}")
    half_extent = float(half_extent)
    if not np.isfinite(half_extent) or half_extent <= 0.0:
        raise ValueError(f"half_extent 必须为正有限值: {half_extent}")

    vertices = triangles.reshape(-1, 3)
    z_min = float(vertices[:, 2].min()) - 1.0
    z_max = float(vertices[:, 2].max()) + 1.0
    center = np.array([xy[0], xy[1], 0.5 * (z_min + z_max)])
    half = np.array([half_extent, half_extent, 0.5 * (z_max - z_min)])

    a0 = triangles[:, 0] - center
    a1 = triangles[:, 1] - center
    a2 = triangles[:, 2] - center
    overlap = mesh_grid._triangle_box_overlap(a0, a1, a2, half)
    selected = triangles[overlap]

    normals = np.cross(
        selected[:, 1] - selected[:, 0], selected[:, 2] - selected[:, 0]
    )
    if len(selected):
        normal_z_ratio = np.abs(normals[:, 2]) / np.linalg.norm(normals, axis=1)
    else:
        normal_z_ratio = np.zeros(0, dtype=np.float64)
    vertical = normal_z_ratio <= np.sin(np.deg2rad(mesh_grid.HORIZONTAL_MAX_ANGLE_DEG))
    horizontal = normal_z_ratio >= np.cos(np.deg2rad(mesh_grid.HORIZONTAL_MAX_ANGLE_DEG))

    return {
        "roi_xy": [float(xy[0]), float(xy[1])],
        "half_extent": half_extent,
        "roi_bounds_xy": [
            float(xy[0] - half_extent),
            float(xy[0] + half_extent),
            float(xy[1] - half_extent),
            float(xy[1] + half_extent),
        ],
        "height_range": [float(height_range[0]), float(height_range[1])],
        "triangle_count": int(overlap.sum()),
        "vertical": height_classification(selected[vertical], height_range),
        "horizontal": height_classification(selected[horizontal], height_range),
        "other_count": int((~vertical & ~horizontal).sum()),
    }


def build_support_mask(floor_mask, resolution, max_support_gap):
    """复现 utils.prepare_navigation_space 的逐列最近地板支撑掩码。"""
    floor_mask = np.asarray(floor_mask, dtype=bool)
    dims = floor_mask.shape
    support = np.zeros(dims, dtype=bool)
    gap_voxels = int(np.floor(float(max_support_gap) / float(resolution) + 1e-9))
    nearest = np.full(dims[:2], -10**9, dtype=np.int64)
    for k in range(dims[2]):
        nearest[floor_mask[:, :, k]] = k
        support[:, :, k] = (k - nearest) <= gap_voxels
    return support


def read_task_path(path):
    """回读 all_tasks.txt，返回与 PointTarget 节点等价的路径；失败返回 None。"""
    lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(lines) < 2 or not lines[0].startswith("Group "):
        return None

    try:
        start = [float(value) for value in lines[1].split()]
        nodes = [{"id": 0, "pos": start[:3]}]
        for index, line in enumerate(lines[2:], start=1):
            values = [float(value) for value in line.split()]
            if len(values) < 7:
                return None
            nodes.append(
                {
                    "id": index,
                    "pos": values[:3],
                    "disturb": values[3:6],
                    "yaw": values[6],
                }
            )
    except (ValueError, IndexError):
        return None
    return nodes


def describe_generation_failure(grid_ctx):
    if len(grid_ctx.get("target_pool", [])) == 0:
        return "目标候选池为空"
    start_pool = grid_ctx.get("start_pool", [])
    if len(start_pool) == 0:
        return "起点候选池为空"
    consumed = len(grid_ctx.get("used_start_positions", set())) + len(
        grid_ctx.get("tried_this_group", set())
    )
    if consumed >= len(start_pool):
        return "起点池耗尽"
    return "未找到满足距离/连通约束的目标序列"


def verify_candidate_tasks(grid_ctx, out_dir, seeds=(0, 1, 2), deadline_seconds=120):
    """按 seed 隔离状态，各生成一组两个目标，并回读坐标做完整复查。"""
    output_root = Path(out_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    saved_random_state = random.getstate()
    results = []

    try:
        for seed in seeds:
            seed = int(seed)
            random.seed(seed)
            ctx = dict(grid_ctx)
            for key in (
                "used_start_positions",
                "tried_this_group",
                "seen_orders",
                "start_pool",
                "start_pool_idx",
                "start_pool_source",
                "_last_start_pos",
            ):
                ctx.pop(key, None)

            initial_state = {
                "used": len(ctx.get("used_start_positions", set())),
                "tried": len(ctx.get("tried_this_group", set())),
                "seen": len(ctx.get("seen_orders", set())),
            }
            deadline = time.monotonic() + float(deadline_seconds)
            seed_dir = output_root / f"seed-{seed}"
            item = {
                "seed": seed,
                "groups": 0,
                "validated": False,
                "output_dir": str(seed_dir),
                "output_path": None,
                "prompts_path": None,
                "initial_state": initial_state,
                "final_state": None,
                "path": None,
                "readback_path": None,
                "reason": None,
            }

            try:
                generator = generator_main.PointTarget(2, ctx)
                path = None
                while True:
                    if time.monotonic() > deadline:
                        raise TimeoutError
                    path = generator.generate_targets_path(deadline=deadline)
                    if path and len(path) >= 2:
                        break

                    start_pool = ctx.get("start_pool", [])
                    consumed = len(
                        ctx.get("used_start_positions", set())
                    ) + len(ctx.get("tried_this_group", set()))
                    if not start_pool or consumed >= len(start_pool):
                        item["reason"] = describe_generation_failure(ctx)
                        break

                if not path or len(path) < 2:
                    if item["reason"] is None:
                        item["reason"] = describe_generation_failure(ctx)
                else:
                    seed_dir.mkdir(parents=True, exist_ok=True)
                    generator_main.write_outputs(
                        str(seed_dir),
                        [utils.targets_path_to_txt(path, 0)],
                        [generator.generate_raw_prompts(0, path)],
                    )
                    item["output_path"] = str(seed_dir / "all_tasks.txt")
                    item["prompts_path"] = str(seed_dir / "prompts.txt")
                    readback = read_task_path(item["output_path"])
                    item["readback_path"] = readback
                    validated = (
                        readback is not None
                        and len(readback) >= 2
                        and utils.validate_output_path(
                            readback, ctx, deadline=deadline
                        )
                        is not None
                    )
                    item["groups"] = 1
                    item["validated"] = bool(validated)
                    item["path"] = path
                    if not validated:
                        item["reason"] = "输出回读或规范化复查失败"
            except TimeoutError:
                item["reason"] = "超时"

            item["final_state"] = {
                "used": len(ctx.get("used_start_positions", set())),
                "tried": len(ctx.get("tried_this_group", set())),
                "seen": len(ctx.get("seen_orders", set())),
                "start_pool": len(ctx.get("start_pool", [])),
                "target_pool": len(ctx.get("target_pool", [])),
            }
            results.append(item)
    finally:
        random.setstate(saved_random_state)

    return {
        "seeds": results,
        "successful_seeds": sum(1 for item in results if item["validated"]),
        "total_groups": sum(item["groups"] for item in results),
        "all_validated": bool(results) and all(item["validated"] for item in results),
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digests():
    tool_dir = Path(__file__).resolve().parent
    digests = {}
    for name in SOURCE_FILES:
        path = tool_dir / name
        digests[name] = sha256_file(path) if path.exists() else None
    return digests


def build_parser():
    parser = argparse.ArgumentParser(description="scene2data 目标生成诊断")
    parser.add_argument("--scene-path", required=True, help="场景目录")
    parser.add_argument("--out-dir", required=True, help="证据输出目录")
    parser.add_argument(
        "--domain",
        choices=("current", "floor-coverage"),
        default="current",
        help="诊断使用的建域方式",
    )
    parser.add_argument(
        "--probe-xy",
        nargs=2,
        type=float,
        action="append",
        default=[],
        help="可重复的 ROI 中心世界 XY",
    )
    parser.add_argument("--probe-half-extent", type=float, default=0.5, help="ROI 半边长 (m)")
    parser.add_argument(
        "--verify-tasks",
        action="store_true",
        help="按 seed 0/1/2 各尝试生成一组两个目标并回读验证",
    )
    return parser


def run_diagnostic(args):
    scene_path = Path(args.scene_path)
    glb_path = scene_path / mesh_grid.GLB_RELATIVE_PATH
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    height_range = tuple(float(value) for value in utils.DEFAULT_HEIGHT_RANGE)
    resolution = mesh_grid.DEFAULT_RESOLUTION
    started = time.monotonic()

    mesh = mesh_grid._load_world_mesh_function()(glb_path, "splat-transform")
    occ, origin = mesh_grid.voxelize_surface(mesh, resolution)
    domain_builder = (
        mesh_grid.build_floor_coverage_domain
        if args.domain == "floor-coverage"
        else mesh_grid.build_navigation_domain
    )
    domain = domain_builder(
        mesh,
        origin,
        occ.shape,
        resolution,
        height_range=height_range,
        max_support_gap=utils.GROUND_SUPPORT_GAP_M,
    )
    grid_ctx = {
        "occ": occ,
        "occ_inflated": mesh_grid.inflate_obstacles(occ, mesh_grid.INFLATION_STEPS),
        "origin": origin,
        "resolution": resolution,
        "dims": occ.shape,
        **domain,
    }
    utils.prepare_navigation_space(grid_ctx)

    navigation_mask = np.asarray(grid_ctx["navigation_mask"], dtype=bool)
    floor_mask = np.asarray(grid_ctx["floor_mask"], dtype=bool)
    safe_mask = np.asarray(grid_ctx["safe_mask"], dtype=bool)
    dims = tuple(int(value) for value in occ.shape)

    z_low = origin[2] + np.arange(dims[2]) * resolution
    z_high = z_low + resolution
    height_band = (z_high > height_range[0] + mesh_grid.EPS) & (
        z_low < height_range[1] - mesh_grid.EPS
    )

    obstacle_clearance = ndimage.binary_dilation(
        grid_ctx["occ_inflated"], structure=np.ones((3, 3, 3), dtype=bool)
    )
    pad = utils.INFLATION_STEP + 1
    padded_navigation = np.pad(
        navigation_mask, pad, mode="constant", constant_values=False
    )
    boundary_padded = ndimage.binary_dilation(
        utils._spherical_inflation(~padded_navigation, utils.INFLATION_STEP),
        structure=np.ones((3, 3, 3), dtype=bool),
    )
    boundary_clearance = boundary_padded[pad:-pad, pad:-pad, pad:-pad]
    support = build_support_mask(
        floor_mask, resolution, utils.GROUND_SUPPORT_GAP_M
    )

    counts = {
        "grid_dims": list(dims),
        "occupied_voxels": int(np.count_nonzero(occ)),
        "inflated_occupied_voxels": int(np.count_nonzero(grid_ctx["occ_inflated"])),
        "navigation_voxels": int(np.count_nonzero(navigation_mask)),
        "navigation_height_band_voxels": int(
            np.count_nonzero(navigation_mask & height_band[None, None, :])
        ),
        "boundary_clearance_voxels": int(np.count_nonzero(boundary_clearance)),
        "navigation_masked_by_boundary": int(
            np.count_nonzero(navigation_mask & boundary_clearance)
        ),
        "navigation_masked_by_obstacle": int(
            np.count_nonzero(navigation_mask & obstacle_clearance)
        ),
        "navigation_without_support": int(
            np.count_nonzero(navigation_mask & ~support)
        ),
        "safe_voxels": int(np.count_nonzero(safe_mask)),
        "safe_height_band_voxels": int(
            np.count_nonzero(safe_mask & height_band[None, None, :])
        ),
        "target_pool_voxels": int(len(grid_ctx["target_pool"])),
    }

    thickest = None
    point = thickest_navigation_point(
        navigation_mask, origin, resolution, height_range
    )
    if point is not None:
        index = utils.world_to_grid(point, grid_ctx)
        distance = navigation_inside_distance(navigation_mask)
        thickest = {
            "point": point,
            "index": [int(value) for value in index],
            "distance_cells": float(distance[index]),
            "distance_m": float(distance[index] * resolution),
        }

    probes = []
    for index, xy in enumerate(args.probe_xy):
        geometry = probe_geometry(mesh, xy, args.probe_half_extent, height_range)
        geometry["probe_index"] = index
        probes.append(geometry)

    verification = None
    if args.verify_tasks:
        verification = verify_candidate_tasks(
            grid_ctx,
            out_dir / "tasks",
            seeds=(0, 1, 2),
            deadline_seconds=120,
        )

    diagnostic = {
        "tool": "diagnose",
        "version": DIAGNOSTIC_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "inputs": {
            "scene_path": str(scene_path),
            "glb_path": str(glb_path),
            "glb_sha256": sha256_file(glb_path),
            "source_sha256": source_digests(),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "trimesh": trimesh.__version__,
            },
        },
        "parameters": {
            "domain": args.domain,
            "resolution": resolution,
            "height_range": list(height_range),
            "max_support_gap": utils.GROUND_SUPPORT_GAP_M,
            "probe_half_extent": args.probe_half_extent,
        },
        "origin": [float(value) for value in origin],
        "dims": list(dims),
        "boundary_stats": grid_ctx["boundary_stats"],
        "counts": counts,
        "thickest_navigation_point": thickest,
        "horizontal_surface_layers": horizontal_surface_layers(mesh, resolution),
        "probes": probes,
        "candidate_verification": verification,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }

    np.savez_compressed(
        out_dir / "masks.npz",
        navigation_mask=navigation_mask,
        floor_mask=floor_mask,
        occ=occ,
        occ_inflated=grid_ctx["occ_inflated"],
        boundary_clearance=boundary_clearance,
        obstacle_clearance=obstacle_clearance,
        support=support,
        safe_mask=safe_mask,
    )
    (out_dir / "diagnostic.json").write_text(
        json.dumps(diagnostic, ensure_ascii=False, indent=2)
    )

    print(
        f"[diagnose] {scene_path.name}: 导航域={counts['navigation_voxels']} "
        f"高度带={counts['navigation_height_band_voxels']} "
        f"边界拒绝={counts['navigation_masked_by_boundary']} "
        f"安全={counts['safe_voxels']} 候选={counts['target_pool_voxels']}"
    )
    if verification is not None:
        print(
            f"[diagnose] 候选验证: 成功 seed={verification['successful_seeds']}"
            f"/{len(verification['seeds'])}，"
            f"回读全部通过={verification['all_validated']}"
        )
    print(f"[diagnose] 证据已写入 {out_dir}")
    return diagnostic


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    run_diagnostic(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
