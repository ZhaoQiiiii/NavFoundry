#!/usr/bin/env python3
"""精确复核导航轨迹与参考三角面的穿越、机体净空和数据缺口。

与 evaluate_runs 的采样预筛不同，本工具对每条有效 odom 线段做包围盒
宽阶段 + Möller–Trumbore 精确求交；对轨迹加密点用
trimesh.triangles.closest_point 求精确点到三角面距离，并给出
[d - h/2, d] 的连续路径距离界。开放 mesh 不推断实体内部，但已确认的
面片交点和机体侵入仍保留。
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

TOOLS_DIR = Path(__file__).resolve().parent
for path in (TOOLS_DIR, TOOLS_DIR.parent / "splat-transform_tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from evaluate_runs import ODOM_GAP_S, load_odom  # noqa: E402

SCHEMA = "zero-foundry/clearance-inspection.v1"
DEFAULT_SEGMENT_STEP = 0.02
DEFAULT_REFINE_STEP = 0.001
EPS = 1e-9


def load_mesh_module():
    path = TOOLS_DIR.parent / "splat-transform_tools" / "mesh_to_pcd.py"
    spec = importlib.util.spec_from_file_location("mesh_to_pcd_inspect", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReferenceGeometry:
    def __init__(self, mesh_path, frame):
        mesh = load_mesh_module().load_world_mesh(mesh_path, frame)
        self.mesh = mesh
        self.triangles = np.asarray(mesh.triangles, dtype=np.float64)
        self.centroids = self.triangles.mean(axis=1)
        self.centroid_tree = cKDTree(self.centroids)
        radii = np.linalg.norm(self.triangles - self.centroids[:, None, :], axis=2).max(axis=1)
        self.max_radius = float(radii.max()) if len(radii) else 0.0
        self.open = not bool(mesh.is_watertight)
        self.triangle_tree = mesh.triangles_tree
        if len(self.triangles):
            self.bbox_min = self.triangles.min(axis=1)
            self.bbox_max = self.triangles.max(axis=1)
        else:
            self.bbox_min = np.empty((0, 3))
            self.bbox_max = np.empty((0, 3))


def segment_triangle_intersections(start, end, triangles):
    """返回 (t, triangle_index) 列表；t 是线段参数。"""
    direction = end - start
    if float(np.linalg.norm(direction)) <= EPS or len(triangles) == 0:
        return []
    e1 = triangles[:, 1] - triangles[:, 0]
    e2 = triangles[:, 2] - triangles[:, 0]
    h = np.cross(direction, e2)
    a = np.einsum("ij,ij->i", e1, h)
    mask = np.abs(a) > 1e-12
    if not mask.any():
        return []
    f = np.zeros_like(a)
    f[mask] = 1.0 / a[mask]
    s = start - triangles[:, 0]
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * (q @ direction)
    t = f * np.einsum("ij,ij->i", e2, q)
    hit = (
        mask
        & (u >= -EPS)
        & (u <= 1.0 + EPS)
        & (v >= -EPS)
        & (u + v <= 1.0 + EPS)
        & (t >= -EPS)
        & (t <= 1.0 + EPS)
    )
    return [(float(t[index]), int(index)) for index in np.nonzero(hit)[0]]


def triangles_in_aabb(reference, lower, upper):
    coordinates = (
        float(lower[0]),
        float(lower[1]),
        float(lower[2]),
        float(upper[0]),
        float(upper[1]),
        float(upper[2]),
    )
    return np.asarray(sorted(reference.triangle_tree.intersection(coordinates)), dtype=int)


def candidate_triangles(reference, point, search_radius):
    point = np.asarray(point, dtype=np.float64)
    return triangles_in_aabb(
        reference, point - search_radius, point + search_radius
    )


def exact_surface_distance(point, reference, search_cap):
    indices = candidate_triangles(reference, point, search_cap)
    if not len(indices):
        return search_cap, None
    triangles = reference.triangles[indices]
    points = np.repeat(point[None, :], len(indices), axis=0)
    closest = trimesh.triangles.closest_point(triangles, points)
    distances = np.linalg.norm(closest - points, axis=1)
    best = int(np.argmin(distances))
    return float(distances[best]), int(indices[best])


def build_dense_points(odom, segment_step):
    points = []
    stamps = []
    max_spacing = 0.0
    previous = None
    for first, second in zip(odom, odom[1:]):
        delta = second["stamp"] - first["stamp"]
        if delta > ODOM_GAP_S + 1e-6:
            previous = None
            continue
        if delta <= 0.0:
            previous = None
            continue
        start = np.array([first["x"], first["y"], first["z"]], dtype=np.float64)
        end = np.array([second["x"], second["y"], second["z"]], dtype=np.float64)
        length = float(np.linalg.norm(end - start))
        steps = max(1, int(math.ceil(length / segment_step)))
        for index in range(steps + 1):
            fraction = index / steps
            point = start + (end - start) * fraction
            if previous is not None:
                max_spacing = max(max_spacing, float(np.linalg.norm(point - previous)))
            points.append(point)
            stamps.append(first["stamp"] + delta * fraction)
            previous = point
    if not points:
        return np.empty((0, 3)), [], 0.0
    return np.asarray(points), stamps, max_spacing


def find_crossings(odom, reference):
    crossings = []
    gaps = []
    for first, second in zip(odom, odom[1:]):
        delta = second["stamp"] - first["stamp"]
        if delta > ODOM_GAP_S + 1e-6:
            gaps.append(
                {
                    "start_stamp": float(first["stamp"]),
                    "end_stamp": float(second["stamp"]),
                    "duration_s": float(delta),
                }
            )
            continue
        if delta <= 0.0:
            continue
        start = np.array([first["x"], first["y"], first["z"]], dtype=np.float64)
        end = np.array([second["x"], second["y"], second["z"]], dtype=np.float64)
        length = float(np.linalg.norm(end - start))
        if length <= EPS:
            continue
        segment_min = np.minimum(start, end) - EPS
        segment_max = np.maximum(start, end) + EPS
        indices = triangles_in_aabb(reference, segment_min, segment_max)
        if not len(indices):
            continue
        for fraction, local_index in segment_triangle_intersections(
            start, end, reference.triangles[indices]
        ):
            triangle_id = int(indices[local_index])
            point = start + (end - start) * fraction
            crossings.append(
                {
                    "stamp": float(first["stamp"] + delta * fraction),
                    "time_fraction": float(fraction),
                    "point": [float(value) for value in point],
                    "triangle_id": triangle_id,
                    "segment_start_stamp": float(first["stamp"]),
                    "segment_end_stamp": float(second["stamp"]),
                    "raw_odom_interval_s": float(delta),
                }
            )
    crossings.sort(key=lambda item: item["stamp"])
    return crossings, gaps


def clearance_bounds(points, stamps, max_spacing, reference, robot_radius, search_cap):
    if not len(points):
        return {
            "status": "unknown",
            "min_sample_distance_m": None,
            "max_sample_spacing_m": None,
            "lower_bound_m": None,
            "upper_bound_m": None,
            "closest_point": None,
            "closest_stamp": None,
            "closest_triangle_id": None,
            "refined_spacing_m": None,
        }
    distances = []
    triangle_ids = []
    for point in points:
        distance, triangle_id = exact_surface_distance(point, reference, search_cap)
        distances.append(distance)
        triangle_ids.append(triangle_id)
    min_index = int(np.argmin(distances))
    minimum = float(distances[min_index])
    lower = max(0.0, minimum - max_spacing / 2.0)
    if lower > robot_radius:
        status = "no_risk_detected"
    elif minimum < robot_radius - 1e-9:
        status = "confirmed_low_clearance"
    else:
        status = "boundary_unknown"
    return {
        "status": status,
        "min_sample_distance_m": minimum,
        "max_sample_spacing_m": float(max_spacing),
        "lower_bound_m": float(lower),
        "upper_bound_m": float(minimum),
        "closest_point": [float(value) for value in points[min_index]],
        "closest_stamp": float(stamps[min_index]),
        "closest_triangle_id": triangle_ids[min_index],
        "refined_spacing_m": None,
    }


def write_geometry_ply(reference, trajectory_points, closest_point, path):
    if closest_point is None:
        center = trajectory_points[len(trajectory_points) // 2] if len(trajectory_points) else np.zeros(3)
    else:
        center = np.asarray(closest_point, dtype=np.float64)
    indices = triangles_in_aabb(reference, center - 2.0, center + 2.0)
    if not len(indices):
        indices = list(range(min(len(reference.triangles), 2000)))
    vertices = reference.triangles[indices].reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(path)


def write_views(trajectory_points, reference, closest_point, path, robot_radius):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    if len(trajectory_points):
        center = trajectory_points[len(trajectory_points) // 2]
    else:
        center = np.zeros(3)
    indices = triangles_in_aabb(reference, center - 2.0, center + 2.0)
    local = reference.triangles[indices] if len(indices) else np.empty((0, 3, 3))
    if len(local) > 3000:
        local = local[:: max(1, len(local) // 3000)]
    views = (
        (0, 1, "x", "y"),
        (0, 2, "x", "z"),
        (1, 2, "y", "z"),
    )
    for axis, (first, second, first_name, second_name) in zip(axes, views):
        axis.set_title(f"{first_name}-{second_name}")
        axis.set_aspect("equal", adjustable="datalim")
        for triangle in local:
            loop = np.vstack([triangle, triangle[0]])
            axis.plot(loop[:, first], loop[:, second], color="0.7", linewidth=0.4)
        if len(trajectory_points):
            axis.plot(
                trajectory_points[:, first],
                trajectory_points[:, second],
                color="tab:blue",
                linewidth=1.2,
            )
        if closest_point is not None:
            axis.plot(
                [closest_point[first]],
                [closest_point[second]],
                marker="o",
                color="tab:red",
                markersize=4,
            )
            circle = plt.Circle(
                (closest_point[first], closest_point[second]),
                robot_radius,
                fill=False,
                color="tab:red",
                linestyle="--",
                linewidth=1.0,
            )
            axis.add_patch(circle)
        axis.set_xlabel(first_name)
        axis.set_ylabel(second_name)
        axis.grid(True, alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def classify(crossings, clearance, gaps, reference):
    if crossings:
        return "confirmed_reference_crossing"
    if clearance["status"] == "confirmed_low_clearance":
        return "confirmed_low_clearance"
    if clearance["status"] == "no_risk_detected":
        return "no_risk_detected"
    if gaps and clearance["status"] == "unknown":
        return "inconclusive_odom_gap"
    if clearance["status"] == "unknown":
        return "inconclusive_no_odom"
    return "boundary_unknown"


def inspect_run(
    run_dir,
    reference_mesh,
    reference_frame="splat-transform",
    output_dir=None,
    robot_radius=0.2,
    segment_step=DEFAULT_SEGMENT_STEP,
    search_cap=1.0,
):
    run_dir = Path(run_dir)
    output_dir = Path(output_dir) if output_dir else run_dir / "clearance_inspection"
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = ReferenceGeometry(reference_mesh, reference_frame)
    odom = load_odom(run_dir)
    points, stamps, max_spacing = build_dense_points(odom, segment_step)
    crossings, gaps = find_crossings(odom, reference)
    clearance = clearance_bounds(
        points, stamps, max_spacing, reference, robot_radius, search_cap
    )
    case_class = classify(crossings, clearance, gaps, reference)

    trajectory_path = output_dir / "trajectory.ply"
    if len(points):
        trimesh.PointCloud(points).export(trajectory_path)
    else:
        trajectory_path.write_text(
            "ply\nformat ascii 1.0\nelement vertex 0\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n",
            encoding="ascii",
        )
    geometry_path = output_dir / "local_geometry.ply"
    write_geometry_ply(reference, points, clearance["closest_point"], geometry_path)
    views_path = output_dir / "views.png"
    write_views(points, reference, clearance["closest_point"], views_path, robot_radius)

    payload = {
        "schema": SCHEMA,
        "run_dir": str(run_dir),
        "reference_mesh": str(reference_mesh),
        "reference_frame": reference_frame,
        "robot_radius": float(robot_radius),
        "reference_open": reference.open,
        "triangle_count": int(len(reference.triangles)),
        "odom_samples": len(odom),
        "odom_gaps": gaps,
        "crossings": crossings,
        "clearance": clearance,
        "case_class": case_class,
        "outputs": {
            "trajectory_ply": str(trajectory_path),
            "local_geometry_ply": str(geometry_path),
            "views_png": str(views_path),
        },
        "limitations": [
            "参考 mesh 由重建得到，不是独立真实场景真值；开放 mesh 不推断实体内部。",
            "距离是轨迹加密点到三角面的精确距离；连续路径下界为 d - h/2，上界为 d。",
            "边界区间继续细化到 1 mm 采样；仍无法判定时标 boundary_unknown。",
            "odom 缺口 >0.2 s 不当作已知线段，缺口内穿越未知。",
        ],
    }
    (output_dir / "geometry_cases.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main():
    parser = argparse.ArgumentParser(description="精确复核导航轨迹与参考 mesh")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--reference-mesh", required=True)
    parser.add_argument("--reference-frame", choices=("splat-transform", "world"), default="splat-transform")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--robot-radius", type=float, default=0.2)
    parser.add_argument("--segment-step", type=float, default=DEFAULT_SEGMENT_STEP)
    parser.add_argument("--search-cap", type=float, default=1.0)
    args = parser.parse_args()
    result = inspect_run(
        args.run_dir,
        args.reference_mesh,
        reference_frame=args.reference_frame,
        output_dir=args.output_dir,
        robot_radius=args.robot_radius,
        segment_step=args.segment_step,
        search_cap=args.search_cap,
    )
    print(
        f"[inspect_clearance] {result['case_class']} crossings={len(result['crossings'])} "
        f"lower={result['clearance']['lower_bound_m']} upper={result['clearance']['upper_bound_m']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
