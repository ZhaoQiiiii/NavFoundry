#!/usr/bin/env python3
"""冻结一个穿面诊断案例：唯一 trial 身份、交点、探针区域与输入摘要。

案例以已确认的 clearance inspection 为起点，但重新从原始 odom、事件和
冻结任务恢复任务窗口；几何结果必须指向同一个 run，避免把同组其它 repeat
的交点误配到本次运行。参考面可信度只记录可核对证据，不把同源 mesh/PCD
一致当成独立真值。
"""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

TOOLS_DIR = Path(__file__).resolve().parent
TOOLS_ROOT = TOOLS_DIR.parent
for path in (TOOLS_DIR, TOOLS_DIR.parent / "splat-transform_tools",
             TOOLS_ROOT / "data_collection"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from evaluate_runs import load_odom  # noqa: E402
from sample_layout import list_scene_samples  # noqa: E402
from sample_summary import SampleAccessError, require_published  # noqa: E402
from inspect_clearance import ReferenceGeometry, exact_surface_distance, triangles_in_aabb  # noqa: E402
from mesh_to_pcd import SPLAT_TO_WORLD  # noqa: E402
from record_run import read_events, read_json  # noqa: E402

SCHEMA = "zero-foundry/crossing-case.v1"
GEOMETRY_SCHEMA = "zero-foundry/clearance-inspection.v1"
DEFAULT_PROBE_RADIUS = 1.0
DEFAULT_ROBOT_RADIUS = 0.2
DEFAULT_GROUP_BUDGET_S = 60.0
DEFAULT_ATTEMPT_TIMEOUT_S = 3600.0
DEPTH_WINDOW_S = 2.0
MIN_DEPTH_M = 0.101
GROUP_PATTERN = re.compile(r"^Group\s+(\d+)\b")
RUN_PATH_MARKER = re.compile(r"(?:^|/)(?:runs|navigation_eval/runs)/")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_entry(path, kind):
    path = Path(path)
    if not path.is_file():
        return None
    return {
        "kind": kind,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def frame_transform(frame):
    """与 mesh_to_pcd 使用同一坐标变换，避免案例与导航地图差一个翻转。"""
    if frame == "splat-transform":
        return SPLAT_TO_WORLD.tolist()
    if frame == "world":
        return np.eye(4).tolist()
    raise ValueError(f"未知 reference_frame: {frame!r}")


def _resolve_stored_path(value, base_dir):
    path = Path(str(value))
    if path.is_absolute():
        return path.resolve()
    candidates = (Path.cwd() / path, Path(base_dir) / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (Path.cwd() / path).resolve()


def _run_matches(geometry_run, run_dir):
    if not geometry_run:
        return False
    stored = _resolve_stored_path(geometry_run, Path(run_dir).parent)
    if stored == Path(run_dir).resolve():
        return True
    return stored.name == Path(run_dir).name


def _repeat_from_collection(collection):
    for key in ("attempt_id", "repeat_id", "repeat"):
        value = collection.get(key)
        if value:
            return str(value)
    return ""


def _group_from_collection(collection, run_dir):
    value = collection.get("group_id")
    if value:
        return str(value)
    match = re.search(r"_g(\d+)_", Path(run_dir).name)
    return match.group(1) if match else ""


def _cycle_from_collection(collection, run_dir):
    value = collection.get("cycle")
    try:
        return int(value)
    except (TypeError, ValueError):
        match = re.search(r"_c(\d+)_", Path(run_dir).name)
        return int(match.group(1)) if match else 0


def _nearest_experiment(run_dir):
    for parent in Path(run_dir).resolve().parents:
        experiment_path = parent / "experiment.json"
        if experiment_path.is_file():
            return parent, read_json(experiment_path, {}) or {}
    return None, {}


def resolve_identity(run_dir, geometry):
    """恢复唯一 (repeat, group, target, cycle, run)；有歧义直接失败。"""
    run_dir = Path(run_dir).resolve()
    collection = read_json(run_dir / "collection.json", {}) or {}
    run_id = str(collection.get("run_id") or run_dir.name)
    geometry_run = geometry.get("run_dir")
    if not _run_matches(geometry_run, run_dir):
        raise ValueError(
            f"几何结果的 run 与输入不唯一: geometry={geometry_run!r} run={run_dir}"
        )
    repeat_id = _repeat_from_collection(collection)
    if not repeat_id:
        raise ValueError("collection.json 缺少 attempt_id/repeat_id，不能猜 repeat")
    group_id = _group_from_collection(collection, run_dir)
    if not group_id:
        raise ValueError("collection.json 缺少 group_id")
    cycle = _cycle_from_collection(collection, run_dir)
    if cycle <= 0:
        raise ValueError("collection.json 缺少有效 cycle")
    events = read_events(run_dir)
    target_indices = sorted(
        {
            event.get("target_index")
            for event in events
            if event.get("event") == "goal_published" and event.get("target_index") is not None
        }
    )
    if len(target_indices) != 1:
        raise ValueError(f"run 内目标身份不唯一: target_indices={target_indices}")
    target_index = int(target_indices[0])
    candidate = run_dir.parent.parent.name if run_dir.parent.name == "runs" else run_dir.parent.name
    experiment_dir, experiment = _nearest_experiment(run_dir)
    experiment_id = str(experiment.get("experiment_id") or (experiment_dir.name if experiment_dir else ""))
    return {
        "experiment": experiment_id,
        "experiment_dir": str(experiment_dir) if experiment_dir else "",
        "candidate": candidate,
        "scene": str(collection.get("scene_name") or ""),
        "scene_key": str(collection.get("scene_key") or candidate),
        "repeat_id": repeat_id,
        "group_id": group_id,
        "target_index": target_index,
        "cycle": cycle,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "collection": collection,
        "events": events,
    }


def goal_events(events):
    published = [event for event in events if event.get("event") == "goal_published"]
    adjusted = [event for event in events if event.get("event") == "goal_adjusted"]
    reached = [event for event in events if event.get("event") == "reached"]
    return published, adjusted, reached


def parse_group_blocks(tasks_file):
    blocks = []
    current = None
    for line in Path(tasks_file).read_text(encoding="utf-8").splitlines():
        match = GROUP_PATTERN.match(line.strip())
        if match:
            if current is not None:
                blocks.append(current)
            current = {"group_id": match.group(1), "lines": []}
            continue
        if current is None:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        current["lines"].append(stripped)
    if current is not None:
        blocks.append(current)
    return blocks


def _parse_pose(line):
    values = [float(item) for item in line.split()]
    if len(values) < 3:
        raise ValueError(f"任务行少于 3 个坐标: {line!r}")
    return values[:3], values[3:] if len(values) > 3 else []


def load_frozen_task(plan_dir, group_id, target_index):
    plan_dir = Path(plan_dir)
    tasks_file = plan_dir / "all_tasks.txt"
    if not tasks_file.is_file():
        raise ValueError(f"冻结任务不存在: {tasks_file}")
    blocks = {block["group_id"]: block for block in parse_group_blocks(tasks_file)}
    if group_id not in blocks:
        raise ValueError(f"冻结任务缺少 group {group_id}")
    lines = blocks[group_id]["lines"]
    if len(lines) < 2:
        raise ValueError(f"group {group_id} 没有目标行")
    start, start_pose = _parse_pose(lines[0])
    targets = lines[1:]
    if target_index < 1 or target_index > len(targets):
        raise ValueError(f"target_index={target_index} 超出 group {group_id} 的 {len(targets)} 个目标")
    requested, target_pose = _parse_pose(targets[target_index - 1])
    prompt = ""
    prompts_path = plan_dir / "prompts.txt"
    if prompts_path.is_file():
        lines_prompt = prompts_path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines_prompt):
            if line.strip() == f"Group {group_id}":
                for following in lines_prompt[index + 1 :]:
                    if following.strip():
                        prompt = following.strip()
                        break
                break
    offset = []
    offset_path = plan_dir / "offset.txt"
    if offset_path.is_file():
        values = [float(item) for item in offset_path.read_text(encoding="utf-8").split()]
        offset = values[:3]
    return {
        "source": "frozen_plan",
        "plan_dir": str(plan_dir),
        "start": start,
        "requested": requested,
        "start_pose": start_pose,
        "target_pose": target_pose,
        "target_count": len(targets),
        "offset": offset,
        "prompt": prompt,
        "tasks_file": str(tasks_file),
    }


def discover_plan_dir(run_dir, identity, explicit=None):
    if explicit:
        return Path(explicit)
    candidates = []
    run_path = Path(run_dir).resolve()
    if run_path.parent.name == "runs":
        candidate_dir = run_path.parent.parent
        candidates.extend([candidate_dir / "plan", candidate_dir / "plan_frozen"])
    experiment_dir = identity.get("experiment_dir")
    if experiment_dir:
        experiment = read_json(Path(experiment_dir) / "experiment.json", {}) or {}
        candidate = (experiment.get("candidates") or {}).get(identity["candidate"]) or {}
        if candidate.get("plan_dir"):
            candidates.append(Path(candidate["plan_dir"]))
    for candidate in candidates:
        if (candidate / "all_tasks.txt").is_file():
            return candidate
    return None


def _stamp(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def classify_task_window(stamp, goal_published, reached):
    stamp = float(stamp)
    if goal_published is None:
        return {
            "goal_published_stamp": None,
            "reached_stamp": reached,
            "inside": False,
            "phase": "unknown",
            "relative_to_goal_s": None,
            "relative_to_reached_s": None,
        }
    goal_published = float(goal_published)
    reached = None if reached is None else float(reached)
    if stamp < goal_published:
        phase = "before_goal"
        inside = False
    elif reached is not None and stamp > reached:
        phase = "after_task"
        inside = False
    else:
        phase = "navigating"
        inside = True
    return {
        "goal_published_stamp": goal_published,
        "reached_stamp": reached,
        "inside": inside,
        "phase": phase,
        "relative_to_goal_s": stamp - goal_published,
        "relative_to_reached_s": None if reached is None else stamp - reached,
    }


def find_odom_segment(odom, stamp, start_stamp=None, end_stamp=None):
    """优先按几何结果记录的原始线段；缺失时才用包含 stamp 的相邻线段。"""
    if start_stamp is not None and end_stamp is not None:
        for first, second in zip(odom, odom[1:]):
            if abs(first["stamp"] - float(start_stamp)) < 1e-6 and abs(second["stamp"] - float(end_stamp)) < 1e-6:
                return first, second
    for first, second in zip(odom, odom[1:]):
        if first["stamp"] <= stamp <= second["stamp"]:
            return first, second
    return None, None


def project_point(point, position, quaternion, width=640, height=480, fx=618.6, fy=618.6, cx=320.0, cy=240.0):
    """把世界点投到 camera0；返回像素、光学系深度和不可投原因。"""
    point = np.asarray(point, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= 0.0:
        return {"status": "invalid_pose", "u": None, "v": None, "depth_m": None}
    quaternion = quaternion / norm
    rotation_world_body = Rotation.from_quat(quaternion).as_matrix().T
    point_body = rotation_world_body @ (point - position)
    body_to_camera = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    point_camera = body_to_camera @ point_body
    depth = float(point_camera[2])
    if depth <= 1e-6:
        return {
            "status": "behind_camera",
            "u": None,
            "v": None,
            "depth_m": depth,
            "point_camera": [float(value) for value in point_camera],
        }
    u = fx * float(point_camera[0]) / depth + cx
    v = fy * float(point_camera[1]) / depth + cy
    if u < 0.0 or u >= width or v < 0.0 or v >= height:
        return {
            "status": "out_of_view",
            "u": float(u),
            "v": float(v),
            "depth_m": depth,
            "point_camera": [float(value) for value in point_camera],
        }
    return {
        "status": "in_view",
        "u": float(u),
        "v": float(v),
        "depth_m": depth,
        "point_camera": [float(value) for value in point_camera],
    }


def discover_data_dir(run_dir, identity, collection_scene_dir=None):
    run_dir = Path(run_dir).resolve()
    if collection_scene_dir is not None:
        rows = list_scene_samples(
            collection_scene_dir, published_only=True,
            group_id=str(identity["group_id"]))
        for row in rows:
            if row["target_index"] == identity["target_index"]:
                return row["directory"]
        return None
    group_dirs = []
    if run_dir.parent.name == "runs":
        group_dirs.append(run_dir.parents[2] / "groups" / str(identity["group_id"]))
    experiment_dir = identity.get("experiment_dir")
    if experiment_dir:
        group_dirs.append(
            Path(experiment_dir)
            / "attempts"
            / str(identity["candidate"])
            / str(identity["repeat_id"])
            / "groups"
            / str(identity["group_id"])
        )
    for group_dir in group_dirs:
        if not group_dir.is_dir():
            continue
        direct = group_dir / str(identity["target_index"])
        candidates = [direct]
        if identity.get("cycle"):
            candidates.append(direct / str(identity["cycle"]))
        candidates.extend(sorted(
            path for path in direct.glob("*") if path.is_dir()))
        for candidate in candidates:
            if _is_published_sample(candidate):
                return candidate
    return None


def _is_published_sample(data_dir):
    try:
        require_published(data_dir)
    except SampleAccessError:
        return False
    return True


def load_data_rows(data_dir):
    data_dir = Path(data_dir)
    if not _is_published_sample(data_dir):
        return []
    try:
        with np.load(data_dir / "trajectory.npz", allow_pickle=False) as data:
            positions = np.asarray(data["p"], dtype=np.float64)
            quats = np.asarray(data["q"], dtype=np.float64)
        timestamps = np.load(
            data_dir / "timestamps.npy", mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, KeyError):
        return []
    if positions.ndim != 2 or positions.shape[1] != 3:
        return []
    if quats.ndim != 2 or quats.shape[1] != 4:
        return []
    if timestamps.ndim != 1:
        return []
    frames = int(positions.shape[0])
    if quats.shape[0] != frames or timestamps.shape[0] != frames:
        return []
    has_rgb = (data_dir / "rgb.npy").is_file()
    has_depth = (data_dir / "depth.npy").is_file()
    rows = []
    for index in range(frames):
        w, x, y, z = [float(value) for value in quats[index]]
        rows.append({
            "stamp": float(timestamps[index]),
            "position": [float(value) for value in positions[index]],
            "quaternion": [x, y, z, w],
            "rgb_index": index if has_rgb else None,
            "depth_index": index if has_depth else None,
            "rgb": "rgb.npy" if has_rgb else "",
            "depth": "depth.npy" if has_depth else "",
        })
    rows.sort(key=lambda item: item["stamp"])
    return rows


def _load_depth_array(path, index=None):
    path = Path(path)
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim == 3:
            if index is None:
                raise ValueError("depth index is required")
            array = array[int(index)]
        return np.asarray(array)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as stored:
            return np.asarray(stored["depth"])
    from PIL import Image

    return np.asarray(Image.open(path))


def _load_rgb_array(path, index=None):
    path = Path(path)
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim == 4:
            if index is None:
                raise ValueError("rgb index is required")
            array = array[int(index)]
        return np.ascontiguousarray(array)
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def _sample_depth(depth_path, u, v, index=None, radius=2):
    try:
        array = _load_depth_array(depth_path, index)
    except (OSError, ValueError, KeyError):
        return None
    if array.ndim != 2:
        return None
    x = int(round(u))
    y = int(round(v))
    x0, x1 = max(0, x - radius), min(array.shape[1], x + radius + 1)
    y0, y1 = max(0, y - radius), min(array.shape[0], y + radius + 1)
    values = array[y0:y1, x0:x1].astype(np.float64)
    values = values[np.isfinite(values) & (values > 0.0)]
    if not len(values):
        return None
    depth_m = float(np.median(values))
    # 渲染器把过近像素裁剪到 100 mm；该值不能当作有效深度证据。
    return depth_m if depth_m > MIN_DEPTH_M else None


def image_evidence(crossing, data_rows, data_dir):
    if not data_rows:
        return {"status": "no_data", "basis": "没有与 run 同步的 npy 样本"}
    candidate_rows = [
        row
        for row in data_rows
        if abs(row["stamp"] - float(crossing["stamp"])) <= DEPTH_WINDOW_S
    ]
    if not candidate_rows:
        return {"status": "no_synced_frame", "basis": f"交点前后 {DEPTH_WINDOW_S:.1f} s 无同步帧"}
    best = None
    saw_in_view = False
    for row in candidate_rows:
        projected = project_point(crossing["point"], row["position"], row["quaternion"])
        if projected["status"] != "in_view":
            continue
        saw_in_view = True
        depth_path = (
            Path(data_dir) / row["depth"] if row.get("depth") else None)
        rgb_path = (
            Path(data_dir) / row["rgb"] if row.get("rgb") else None)
        depth_index = row.get("depth_index")
        depth_m = (
            _sample_depth(depth_path, projected["u"], projected["v"],
                          depth_index)
            if depth_path is not None else None)
        if depth_m is None:
            continue
        residual = depth_m - projected["depth_m"]
        entry = {
            "status": "consistent" if abs(residual) <= 0.15 + 0.03 * depth_m else "inconsistent",
            "frame_stamp": row["stamp"],
            "frame_delta_s": row["stamp"] - float(crossing["stamp"]),
            "u": projected["u"],
            "v": projected["v"],
            "camera_depth_m": projected["depth_m"],
            "depth_image_m": depth_m,
            "depth_residual_m": residual,
            "rgb": str(rgb_path) if rgb_path else "",
            "rgb_index": row.get("rgb_index"),
            "depth": str(depth_path) if depth_path else "",
            "depth_index": depth_index,
        }
        if best is None or abs(entry["depth_residual_m"]) < abs(best["depth_residual_m"]):
            best = entry
    if best is not None:
        best["basis"] = "交点投影处深度图与相机几何距离比较"
        return best
    if saw_in_view:
        return {"status": "no_depth", "basis": "交点可投影，但深度图无有效值"}
    return {"status": "out_of_view", "basis": "交点前后同步帧均未投影到前视相机"}


def _face_details(reference, triangle_id):
    triangles = reference.triangles
    if triangle_id < 0 or triangle_id >= len(triangles):
        raise ValueError(f"triangle_id 越界: {triangle_id}")
    triangle = triangles[triangle_id]
    normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    area = float(np.linalg.norm(normal) * 0.5)
    if np.linalg.norm(normal) > 0.0:
        normal = normal / np.linalg.norm(normal)
    abs_z = abs(float(normal[2]))
    if abs_z >= 0.9:
        orientation = "horizontal_up" if normal[2] > 0.0 else "horizontal_down"
    elif abs_z <= 0.2:
        orientation = "vertical"
    else:
        orientation = "oblique"
    return {
        "triangle_id": int(triangle_id),
        "vertices": [[float(value) for value in vertex] for vertex in triangle],
        "centroid": [float(value) for value in triangle.mean(axis=0)],
        "normal": [float(value) for value in normal],
        "area_m2": area,
        "orientation": orientation,
    }


def _point_face_distance(point, face):
    triangle = np.asarray(face["vertices"], dtype=np.float64)
    closest = trimesh.triangles.closest_point(triangle[None, :, :], np.asarray(point)[None, :])
    return float(np.linalg.norm(closest[0] - np.asarray(point)))


def _build_probe_regions(crossings, radius, robot_radius):
    regions = []
    for index, crossing in enumerate(crossings):
        center = np.asarray(crossing["point"], dtype=np.float64)
        regions.append(
            {
                "crossing_index": index,
                "center": [float(value) for value in center],
                "radius_m": float(radius),
                "robot_radius_m": float(robot_radius),
                "lower": [float(value) for value in center - radius],
                "upper": [float(value) for value in center + radius],
            }
        )
    return regions


def _union_bounds(regions):
    if not regions:
        return None
    lower = np.min([region["lower"] for region in regions], axis=0)
    upper = np.max([region["upper"] for region in regions], axis=0)
    return {
        "lower": [float(value) for value in lower],
        "upper": [float(value) for value in upper],
    }


def _write_local_geometry(reference, bounds, path, trajectory_points):
    if bounds is None:
        indices = np.empty(0, dtype=int)
    else:
        indices = triangles_in_aabb(reference, bounds["lower"], bounds["upper"])
    if len(indices):
        triangles = reference.triangles[indices]
        vertices = triangles.reshape(-1, 3)
        faces = np.arange(len(vertices)).reshape(-1, 3)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        mesh.export(path)
    else:
        trimesh.Trimesh(vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=int), process=False).export(path)


def _write_overlay(odom, reference, crossings, regions, start, requested, adjusted, path, robot_radius):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = np.asarray([[row["x"], row["y"], row["z"]] for row in odom], dtype=np.float64)
    if len(points):
        center = points[len(points) // 2]
    elif crossings:
        center = np.asarray(crossings[0]["point"])
    else:
        center = np.zeros(3)
    indices = triangles_in_aabb(reference, center - 2.5, center + 2.5)
    local = reference.triangles[indices] if len(indices) else np.empty((0, 3, 3))
    if len(local) > 3000:
        local = local[:: max(1, len(local) // 3000)]
    views = ((0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z"))
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for axis, (first, second, first_name, second_name) in zip(axes, views):
        for triangle in local:
            loop = np.vstack([triangle, triangle[0]])
            axis.plot(loop[:, first], loop[:, second], color="0.72", linewidth=0.35)
        if len(points):
            axis.plot(points[:, first], points[:, second], color="tab:blue", linewidth=1.4, label="odom")
        for index, crossing in enumerate(crossings):
            point = crossing["point"]
            axis.plot([point[first]], [point[second]], "x", color="tab:red", markersize=8)
            axis.add_patch(
                plt.Circle(
                    (point[first], point[second]),
                    robot_radius,
                    fill=False,
                    color="tab:red",
                    linestyle="--",
                    linewidth=1.0,
                )
            )
            axis.annotate(str(index), (point[first], point[second]), textcoords="offset points", xytext=(5, 4))
        axis.plot([start[first]], [start[second]], "o", color="tab:green", label="start")
        axis.plot([requested[first]], [requested[second]], "s", color="tab:orange", label="requested")
        if adjusted is not None:
            axis.plot([adjusted[first]], [adjusted[second]], "d", color="tab:purple", label="adjusted")
        axis.set_title(f"{first_name}-{second_name}")
        axis.set_xlabel(first_name)
        axis.set_ylabel(second_name)
        axis.set_aspect("equal", adjustable="datalim")
        axis.grid(True, alpha=0.2)
    axes[0].legend(loc="best", fontsize=8)
    figure.suptitle("crossing case: reference triangles, odom, crossings (0.2 m body circle)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def _write_reference_evidence(crossings, path, crop_radius=45):
    """把每个交点的 RGB/深度局部图排成可复查的 contact sheet。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    columns = max(1, len(crossings))
    figure, axes = plt.subplots(2, columns, figsize=(3.6 * columns, 6.4), squeeze=False)
    for index, crossing in enumerate(crossings):
        evidence = crossing.get("image_evidence") or {}
        rgb_axis = axes[0][index]
        depth_axis = axes[1][index]
        rgb_axis.set_title(f"crossing {index}: {evidence.get('status', 'unknown')}", fontsize=8)
        rgb_axis.axis("off")
        depth_axis.axis("off")
        if evidence.get("status") not in ("consistent", "inconsistent"):
            rgb_axis.text(0.05, 0.5, evidence.get("status", "no image"), fontsize=7, va="center", wrap=True)
            depth_axis.text(0.05, 0.5, "depth unavailable", fontsize=7, va="center")
            continue
        u = int(round(float(evidence["u"])))
        v = int(round(float(evidence["v"])))
        try:
            rgb_image = _load_rgb_array(
                evidence["rgb"], evidence.get("rgb_index"))
            depth_image = _load_depth_array(
                evidence["depth"], evidence.get("depth_index")).astype(
                    np.float64)
        except (OSError, ValueError, KeyError):
            rgb_axis.text(0.05, 0.5, "image unreadable", fontsize=7, va="center")
            depth_axis.text(0.05, 0.5, "image unreadable", fontsize=7, va="center")
            continue
        x0, x1 = max(0, u - crop_radius), min(rgb_image.shape[1], u + crop_radius)
        y0, y1 = max(0, v - crop_radius), min(rgb_image.shape[0], v + crop_radius)
        rgb_axis.imshow(rgb_image[y0:y1, x0:x1])
        rgb_axis.plot([u - x0], [v - y0], "x", color="red", markersize=10, markeredgewidth=2)
        rgb_axis.text(
            0.02,
            0.02,
            f"u={u} v={v}\nΔ={evidence.get('depth_residual_m'):+.3f} m",
            transform=rgb_axis.transAxes,
            fontsize=7,
            color="white",
            backgroundcolor="black",
            va="bottom",
        )
        depth_crop = depth_image[y0:y1, x0:x1]
        depth_axis.imshow(depth_crop, cmap="viridis")
        depth_axis.plot([u - x0], [v - y0], "x", color="red", markersize=10, markeredgewidth=2)
        depth_axis.text(
            0.02,
            0.02,
            f"camera={evidence.get('camera_depth_m'):.3f} m\nimage={evidence.get('depth_image_m'):.3f} m",
            transform=depth_axis.transAxes,
            fontsize=7,
            color="white",
            backgroundcolor="black",
            va="bottom",
        )
    figure.suptitle("reference surface evidence: front RGB / 16UC1 depth at crossing projection")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def _input_entries(run_dir, scene_dir, plan_dir, reference_path, map_scene_dir=None):
    entries = []
    for name, kind in (
        ("collection.json", "collection"),
        ("events.jsonl", "events"),
        ("run.json", "run_metadata"),
        ("odom.csv", "odom"),
    ):
        entry = manifest_entry(Path(run_dir) / name, kind)
        if entry:
            entries.append(entry)
    for relative, kind in (
        ("output/3dgs.collision.glb", "reference_mesh"),
    ):
        entry = manifest_entry(Path(scene_dir) / relative, kind)
        if entry:
            entries.append(entry)
    map_scene_dir = Path(map_scene_dir) if map_scene_dir else Path(scene_dir)
    entry = manifest_entry(map_scene_dir / "output/mesh_surface.pcd", "navigation_map")
    if entry is None:
        entry = manifest_entry(Path(scene_dir) / "output/mesh_surface.pcd", "navigation_map")
    if entry:
        entries.append(entry)
    if plan_dir:
        for name in ("all_tasks.txt", "prompts.txt", "offset.txt", "plan.json"):
            entry = manifest_entry(Path(plan_dir) / name, f"plan_{name}")
            if entry:
                entries.append(entry)
    if reference_path:
        entry = manifest_entry(reference_path, "inspection_reference_mesh")
        if entry and all(item["path"] != entry["path"] for item in entries):
            entries.append(entry)
    entries.sort(key=lambda item: item["path"])
    return entries


def prepare_case(run_dir, scene_dir, geometry_json, output_dir, plan_dir=None, probe_radius=DEFAULT_PROBE_RADIUS, robot_radius=DEFAULT_ROBOT_RADIUS, collection_scene_dir=None):
    run_dir = Path(run_dir).resolve()
    scene_dir = Path(scene_dir).resolve()
    output_dir = Path(output_dir)
    geometry = read_json(geometry_json, {}) or {}
    if geometry.get("schema") != GEOMETRY_SCHEMA:
        raise ValueError(f"geometry schema 不匹配: {geometry.get('schema')!r}")
    crossings_in = geometry.get("crossings") or []
    if not crossings_in:
        raise ValueError("几何结果没有交点")
    identity = resolve_identity(run_dir, geometry)
    published, adjusted_events, reached = goal_events(identity["events"])
    if not published:
        raise ValueError("run 缺少 goal_published，无法恢复任务窗口")
    requested = published[0].get("requested") or {}
    adjusted = (adjusted_events[0].get("adjusted") if adjusted_events else None) or None
    goal_stamp = _stamp(published[0].get("stamp"))
    reached_stamp = _stamp(reached[0].get("stamp")) if reached else None

    plan_path = discover_plan_dir(run_dir, identity, explicit=plan_dir)
    frozen_task = None
    task_notes = []
    if plan_path is not None:
        frozen_task = load_frozen_task(plan_path, identity["group_id"], identity["target_index"])
        for key in ("x", "y", "z"):
            if abs(float(frozen_task["requested"][{"x": 0, "y": 1, "z": 2}[key]]) - float(requested.get(key, math.nan))) > 0.01:
                raise ValueError(f"冻结任务与 goal_published 的 {key} 不一致")
    else:
        task_notes.append("未找到冻结计划，任务身份仅由事件恢复")

    reference_path = scene_dir / "output" / "3dgs.collision.glb"
    if not reference_path.is_file():
        raise ValueError(f"参考 mesh 不存在: {reference_path}")
    frame = geometry.get("reference_frame") or "splat-transform"
    reference = ReferenceGeometry(reference_path, frame)
    odom = load_odom(run_dir)
    if not odom:
        raise ValueError("run 没有有效 odom")
    start = [float(odom[0]["x"]), float(odom[0]["y"]), float(odom[0]["z"])]
    start_clearance = exact_surface_distance(np.asarray(start), reference, 2.0)
    start_clearance_m = start_clearance[0]
    requested_vec = np.array([float(requested.get("x", 0.0)), float(requested.get("y", 0.0)), float(requested.get("z", 0.0))])
    adjusted_vec = None if not adjusted else np.array([float(adjusted.get("x", 0.0)), float(adjusted.get("y", 0.0)), float(adjusted.get("z", 0.0))])

    data_dir = discover_data_dir(
        run_dir, identity, collection_scene_dir=collection_scene_dir)
    data_rows = load_data_rows(data_dir) if data_dir else []
    crossings = []
    for index, crossing_in in enumerate(crossings_in):
        stamp = _stamp(crossing_in.get("stamp"))
        point = np.asarray(crossing_in.get("point"), dtype=np.float64)
        if stamp is None or point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"交点 {index} 缺少有效 stamp/point")
        triangle_id = int(crossing_in.get("triangle_id", -1))
        face = _face_details(reference, triangle_id)
        face_distance = _point_face_distance(point, face)
        first, second = find_odom_segment(
            odom,
            stamp,
            crossing_in.get("segment_start_stamp"),
            crossing_in.get("segment_end_stamp"),
        )
        if first is None:
            odom_segment = {
                "status": "no_odom_segment",
                "start_stamp": None,
                "end_stamp": None,
                "raw_interval_s": None,
            }
        else:
            odom_segment = {
                "status": "observed",
                "start_stamp": float(first["stamp"]),
                "end_stamp": float(second["stamp"]),
                "raw_interval_s": float(second["stamp"] - first["stamp"]),
                "start": [float(first["x"]), float(first["y"]), float(first["z"])],
                "end": [float(second["x"]), float(second["y"]), float(second["z"])],
            }
        crossing = {
            "index": index,
            "stamp": float(stamp),
            "point": [float(value) for value in point],
            "triangle_id": triangle_id,
            "point_face_distance_m": face_distance,
            "face": face,
            "odom_segment": odom_segment,
            "task_window": classify_task_window(stamp, goal_stamp, reached_stamp),
            "start_distance_m": float(np.linalg.norm(point - np.asarray(start))),
            "requested_distance_m": float(np.linalg.norm(point - requested_vec)),
            "adjusted_distance_m": None if adjusted_vec is None else float(np.linalg.norm(point - adjusted_vec)),
            "image_evidence": image_evidence({"stamp": stamp, "point": point}, data_rows, data_dir) if data_dir else {
                "status": "no_data",
                "basis": "未找到与 run 关联的 npy 样本",
            },
        }
        crossing["near_start"] = crossing["start_distance_m"] < 0.5
        crossing["near_requested"] = crossing["requested_distance_m"] < 0.5
        crossings.append(crossing)
    crossings.sort(key=lambda item: item["stamp"])
    for index, crossing in enumerate(crossings):
        crossing["index"] = index
    regions = _build_probe_regions(crossings, probe_radius, robot_radius)
    bounds = _union_bounds(regions)

    evidence_counts = Counter(crossing["image_evidence"]["status"] for crossing in crossings)
    consistent_count = evidence_counts.get("consistent", 0)
    inconsistent_count = evidence_counts.get("inconsistent", 0)
    if consistent_count and inconsistent_count:
        reference_credibility = "mixed_depth_evidence"
    elif consistent_count:
        reference_credibility = "supported_by_depth"
    elif inconsistent_count:
        reference_credibility = "contradicted_by_depth"
    else:
        reference_credibility = "unknown"

    output_dir.mkdir(parents=True, exist_ok=True)
    local_geometry_path = output_dir / "local_geometry.ply"
    overlay_path = output_dir / "overlay.png"
    evidence_path = output_dir / "reference_evidence.png"
    _write_local_geometry(reference, bounds, local_geometry_path, odom)
    _write_overlay(
        odom,
        reference,
        crossings,
        regions,
        start,
        requested_vec,
        adjusted_vec,
        overlay_path,
        robot_radius,
    )
    _write_reference_evidence(crossings, evidence_path)
    experiment = read_json(Path(identity["experiment_dir"]) / "experiment.json", {}) if identity["experiment_dir"] else {}
    case_id = "_".join(
        part
        for part in (
            identity["experiment"] or "experiment",
            identity["candidate"],
            identity["repeat_id"],
            f"g{identity['group_id']}",
            f"t{identity['target_index']}",
            f"c{identity['cycle']}",
        )
        if part
    )
    payload = {
        "schema": SCHEMA,
        "case_id": case_id,
        "identity": {
            key: identity[key]
            for key in (
                "experiment",
                "candidate",
                "scene",
                "scene_key",
                "repeat_id",
                "group_id",
                "target_index",
                "cycle",
                "run_id",
                "run_dir",
            )
        },
        "run_dir": str(run_dir),
        "scene_dir": str(scene_dir),
        "task": {
            "goal_published_stamp": goal_stamp,
            "goal_adjusted_stamp": _stamp(adjusted_events[0].get("stamp")) if adjusted_events else None,
            "reached_stamp": reached_stamp,
            "requested": requested,
            "adjusted": adjusted,
            "frozen": frozen_task,
            "notes": task_notes,
        },
        "reference": {
            "mesh": str(reference_path),
            "frame": frame,
            "frame_transform": frame_transform(frame),
            "triangle_count": int(len(reference.triangles)),
            "open": bool(reference.open),
            "inspection_mesh": geometry.get("reference_mesh"),
            "start_clearance_m": float(start_clearance_m),
            "start_body_clearance_m": float(start_clearance_m - robot_radius),
            "start_within_robot_radius": bool(start_clearance_m < robot_radius),
            "credibility": reference_credibility,
            "credibility_counts": dict(evidence_counts),
        },
        "crossings": crossings,
        "probe_regions": regions,
        "probe_union": bounds,
        "frozen_config": {
            "robot_radius_m": float(robot_radius),
            "probe_radius_m": float(probe_radius),
            "group_budget_s": float(experiment.get("group_timeout_s") or DEFAULT_GROUP_BUDGET_S),
            "attempt_timeout_s": float(experiment.get("attempt_timeout") or DEFAULT_ATTEMPT_TIMEOUT_S),
            "map_file": "output/mesh_surface.pcd",
            "reference_mesh": "output/3dgs.collision.glb",
            "image": experiment.get("image"),
            "image_id": experiment.get("image_id"),
        },
        "outputs": {
            "local_geometry_ply": str(local_geometry_path),
            "overlay_png": str(overlay_path),
            "reference_evidence_png": str(evidence_path),
        },
        "limitations": [
            "参考 mesh 由重建得到，不是独立真实场景真值；final 地图与参考同源。",
            "深度图一致性只说明该参考面在渲染视图中有回波，不证明其物理属性或独立安全性。",
            "开放 mesh 不推断实体内部；确认交点是相对参考三角面的穿越。",
            "odom 或图像时间同步误差会影响窗口归属，关键窗口缺失时标 unknown。",
        ],
    }
    map_scene_dir = identity["collection"].get("scene_dir")
    payload["run_scene_dir"] = map_scene_dir or ""
    payload["inputs"] = _input_entries(
        run_dir,
        scene_dir,
        plan_path,
        geometry.get("reference_mesh"),
        map_scene_dir=map_scene_dir,
    )
    (output_dir / "case.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "input_manifest.json").write_text(
        json.dumps({"schema": SCHEMA, "case_id": case_id, "files": payload["inputs"]}, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main():
    parser = argparse.ArgumentParser(description="冻结穿面诊断案例")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--scene-dir", required=True)
    parser.add_argument("--geometry-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--plan-dir", default=None)
    parser.add_argument("--collection-scene-dir", default=None)
    parser.add_argument("--probe-radius", type=float, default=DEFAULT_PROBE_RADIUS)
    parser.add_argument("--robot-radius", type=float, default=DEFAULT_ROBOT_RADIUS)
    args = parser.parse_args()
    payload = prepare_case(
        args.run_dir,
        args.scene_dir,
        args.geometry_json,
        args.output_dir,
        plan_dir=args.plan_dir,
        probe_radius=args.probe_radius,
        robot_radius=args.robot_radius,
        collection_scene_dir=args.collection_scene_dir,
    )
    print(
        f"[prepare_crossing_case] {payload['case_id']} crossings={len(payload['crossings'])} "
        f"credibility={payload['reference']['credibility']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
