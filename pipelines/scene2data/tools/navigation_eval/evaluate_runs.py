#!/usr/bin/env python3
"""离线导航实验评估：首次结果、轨迹指标、保守净空与候选配对。

输入是 Task 3 的实验目录：<experiment>/runs/<run_id>/ 或
<experiment>/<candidate>/runs/<run_id>/。参考 mesh 可选；不提供时
几何安全项明确输出 not_evaluated。
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from record_run import classify_run, read_events, read_json  # noqa: E402

SCHEMA = "zero-foundry/navigation-eval.v2"
ODOM_GAP_S = 0.2
TIMESTAMP_EPSILON = 1e-6
START_GRACE_S = 2.0
PAUSE_SPEED = 0.05
PAUSE_MIN_S = 1.0
PAUSE_MIN_DISTANCE = 0.3
REQUESTED_POSITION_RADIUS = 0.3
REQUESTED_POSITION_SPEED = 0.1
REQUESTED_POSITION_HOLD_S = 0.5

PER_TARGET_FIELDS = [
    "candidate",
    "scene",
    "scene_key",
    "repeat_id",
    "group_id",
    "target_index",
    "cycle",
    "run_id",
    "requested_x",
    "requested_y",
    "requested_z",
    "adjusted_x",
    "adjusted_y",
    "adjusted_z",
    "result",
    "first_result",
    "event_result",
    "goal_was_adjusted",
    "reached_event",
    "requested_position_status",
    "requested_position_reached_at",
    "reached_requested",
    "reached_adjusted",
    "reached_any",
    "timeout",
    "renderer_failed",
    "planner_crash",
    "goal_abandoned",
    "missing_data",
    "interrupted",
    "collection_failed",
    "other_failed",
    "collection_status",
    "archive_status",
    "archive_reason",
    "group_status_conflict",
    "duration_s",
    "path_length_m",
    "path_complete",
    "path_gap_count",
    "pause_count",
    "pause_duration_s",
    "max_odom_gap_s",
    "data_gap",
    "clearance_lower_bound_m",
    "clearance_violation",
    "crossed_surface",
    "safe_completion",
    "geometry_evaluated",
    "reference_open",
    "inspection_status",
    "inspection_case_class",
    "inspection_crossed_surface",
    "inspection_lower_bound_m",
    "inspection_upper_bound_m",
    "inspection_closest_triangle_id",
    "inspection_json",
    "notes",
]


def load_mesh_module():
    path = TOOLS_DIR.parent / "splat-transform_tools" / "mesh_to_pcd.py"
    spec = importlib.util.spec_from_file_location("mesh_to_pcd_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReferenceMesh:
    def __init__(self, mesh_path, frame, spacing):
        mesh_module = load_mesh_module()
        self.mesh = mesh_module.load_world_mesh(mesh_path, frame)
        self.spacing = float(spacing)
        self.samples = mesh_module.sample_surface(self.mesh, self.spacing).astype(np.float64)
        self.tree = cKDTree(self.samples)
        self.open = not bool(self.mesh.is_watertight)
        self.triangles = np.asarray(self.mesh.triangles, dtype=np.float64)
        centroids = self.triangles.mean(axis=1)
        self.centroid_index = cKDTree(centroids)
        radii = np.linalg.norm(self.triangles - centroids[:, None, :], axis=2).max(axis=1)
        self.max_radius = float(radii.max()) if len(radii) else 0.0


def load_odom(run_dir):
    path = Path(run_dir) / "odom.csv"
    rows = []
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    rows.append(
                        {
                            "recv_time": float(row["recv_time"]),
                            "stamp": float(row["stamp"]),
                            "x": float(row["x"]),
                            "y": float(row["y"]),
                            "z": float(row["z"]),
                            "vx": float(row["vx"]),
                            "vy": float(row["vy"]),
                            "vz": float(row["vz"]),
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    continue
    except OSError:
        return []
    rows = [
        row
        for row in rows
        if np.isfinite([row["stamp"], row["x"], row["y"], row["z"], row["vx"], row["vy"], row["vz"]]).all()
    ]
    rows.sort(key=lambda item: item["stamp"])
    return rows


def split_event_windows(events):
    windows = []
    current = None
    for event in events:
        if event.get("event") == "goal_published":
            if current is not None:
                windows.append(current)
            current = {"published": event, "events": [event]}
        elif current is not None:
            current["events"].append(event)
    if current is not None:
        windows.append(current)
    for index, window in enumerate(windows[:-1]):
        try:
            window["next_goal_stamp"] = float(windows[index + 1]["published"].get("stamp"))
        except (TypeError, ValueError):
            window["next_goal_stamp"] = None
    if windows:
        windows[-1]["next_goal_stamp"] = None
    return windows


def window_end_stamp(window, odom):
    for event in reversed(window["events"]):
        if event.get("event") in ("reached", "goal_abandoned"):
            try:
                return float(event.get("stamp")), event.get("event")
            except (TypeError, ValueError):
                continue
    next_goal = window.get("next_goal_stamp")
    eligible = [
        row
        for row in odom
        if next_goal is None or row["stamp"] < next_goal - TIMESTAMP_EPSILON
    ]
    if eligible:
        return float(eligible[-1]["stamp"]), None
    return None, None


def sample_vector(row):
    return np.array([row["x"], row["y"], row["z"]], dtype=np.float64)


def speed(row):
    return math.sqrt(row["vx"] ** 2 + row["vy"] ** 2 + row["vz"] ** 2)


def repeat_id_from_value(value):
    match = re.search(r"(?:^|_)(r\d+)(?:_|$)", str(value or ""), re.IGNORECASE)
    return match.group(1).lower() if match else ""


def repeat_id_from_run(collection, run_dir):
    for value in (
        collection.get("attempt_id"),
        collection.get("repeat_id"),
        collection.get("repeat"),
        Path(run_dir).name,
    ):
        repeat_id = repeat_id_from_value(value)
        if repeat_id:
            return repeat_id
    return "r1"


def repeat_sort_key(repeat_id):
    match = re.fullmatch(r"r(\d+)", str(repeat_id or ""), re.IGNORECASE)
    return (0, int(match.group(1)), "") if match else (1, 0, str(repeat_id or ""))


def requested_position_arrival(samples, requested, start_stamp=None, end_stamp=None):
    """判断 odom 是否稳定到达原请求坐标，不用 reached 事件替代几何证据。"""
    result = {
        "status": "unknown",
        "reached_at": None,
        "max_distance_m": None,
        "reason": "",
    }
    if isinstance(requested, dict):
        values = [requested.get(axis) for axis in ("x", "y", "z")]
    elif isinstance(requested, (list, tuple)) and len(requested) >= 3:
        values = list(requested[:3])
    else:
        values = []
    if not values or not all(isinstance(value, (int, float)) for value in values):
        result["reason"] = "no requested position"
        return result
    target = np.array(values, dtype=np.float64)
    window = [
        row
        for row in samples
        if (start_stamp is None or row["stamp"] >= start_stamp - TIMESTAMP_EPSILON)
        and (end_stamp is None or row["stamp"] <= end_stamp + TIMESTAMP_EPSILON)
    ]
    if len(window) < 2:
        result["reason"] = "no odom samples"
        return result

    distances = [float(np.linalg.norm(sample_vector(row) - target)) for row in window]
    result["max_distance_m"] = max(distances)

    # 先按 >0.2 s 的 odom 缺口切块；缺口内不允许推断持续满足。
    blocks = []
    current = []
    for row in window:
        if current and row["stamp"] - current[-1]["stamp"] > ODOM_GAP_S + TIMESTAMP_EPSILON:
            blocks.append(current)
            current = []
        current.append(row)
    if current:
        blocks.append(current)

    near_all = []
    distance_offset = 0
    for block in blocks:
        run_rows = []
        for row in block:
            distance = distances[distance_offset]
            distance_offset += 1
            near = distance <= REQUESTED_POSITION_RADIUS and speed(row) <= REQUESTED_POSITION_SPEED
            if near:
                near_all.append(row)
                run_rows.append(row)
            else:
                if run_rows:
                    if run_rows[-1]["stamp"] - run_rows[0]["stamp"] >= REQUESTED_POSITION_HOLD_S - TIMESTAMP_EPSILON:
                        result.update(
                            {
                                "status": "observed",
                                "reached_at": float(run_rows[0]["stamp"]),
                            }
                        )
                        return result
                run_rows = []
        if run_rows and run_rows[-1]["stamp"] - run_rows[0]["stamp"] >= REQUESTED_POSITION_HOLD_S - TIMESTAMP_EPSILON:
            result.update(
                {
                    "status": "observed",
                    "reached_at": float(run_rows[0]["stamp"]),
                }
            )
            return result

    if not near_all:
        result.update({"status": "not_observed", "reason": "never within tolerance"})
        return result

    # 有接近目标但连续性不足以证明 0.5 s 保持时，若缺口可能藏住保持段，标 unknown。
    gaps = [
        second["stamp"] - first["stamp"]
        for first, second in zip(near_all, near_all[1:])
        if second["stamp"] - first["stamp"] > ODOM_GAP_S + TIMESTAMP_EPSILON
    ]
    span = near_all[-1]["stamp"] - near_all[0]["stamp"]
    boundary_gaps = []
    if start_stamp is not None:
        boundary_gaps.append(max(0.0, near_all[0]["stamp"] - start_stamp))
    if end_stamp is not None:
        boundary_gaps.append(max(0.0, end_stamp - near_all[-1]["stamp"]))
    if (gaps or any(gap > ODOM_GAP_S + TIMESTAMP_EPSILON for gap in boundary_gaps)) and span >= REQUESTED_POSITION_HOLD_S - TIMESTAMP_EPSILON:
        result.update({"status": "unknown", "reason": "odom gap inside hold window"})
        return result
    result.update({"status": "not_observed", "reason": "hold shorter than 0.5 s"})
    return result


def path_length_details(samples):
    total = 0.0
    gap_count = 0
    for first, second in zip(samples, samples[1:]):
        delta = second["stamp"] - first["stamp"]
        if delta > ODOM_GAP_S + TIMESTAMP_EPSILON:
            gap_count += 1
        elif delta > 0.0:
            total += float(np.linalg.norm(sample_vector(second) - sample_vector(first)))
    return total, gap_count, gap_count == 0 and bool(samples)


def path_length(samples):
    return path_length_details(samples)[0]


def gap_statistics(samples):
    gaps = []
    for first, second in zip(samples, samples[1:]):
        delta = second["stamp"] - first["stamp"]
        if delta > ODOM_GAP_S + TIMESTAMP_EPSILON:
            gaps.append(delta)
    return (max(gaps) if gaps else 0.0), bool(gaps)


def detect_pauses(samples, target, start_stamp):
    if target is None:
        return []
    pauses = []
    run_start = None
    last_stamp = None
    for row in samples:
        if row["stamp"] < start_stamp + START_GRACE_S:
            continue
        distance = float(np.linalg.norm(sample_vector(row) - target))
        condition = speed(row) < PAUSE_SPEED and distance > PAUSE_MIN_DISTANCE
        if condition:
            if run_start is None or (last_stamp is not None and row["stamp"] - last_stamp > ODOM_GAP_S + TIMESTAMP_EPSILON):
                run_start = row["stamp"]
            last_stamp = row["stamp"]
        else:
            if run_start is not None:
                duration = last_stamp - run_start
                if duration >= PAUSE_MIN_S:
                    pauses.append((run_start, duration))
                run_start = None
                last_stamp = None
    if run_start is not None:
        duration = last_stamp - run_start
        if duration >= PAUSE_MIN_S:
            pauses.append((run_start, duration))
    return pauses


def segment_intersects_triangles(start, end, triangles):
    direction = end - start
    e1 = triangles[:, 1] - triangles[:, 0]
    e2 = triangles[:, 2] - triangles[:, 0]
    h = np.cross(direction, e2)
    a = np.einsum("ij,ij->i", e1, h)
    mask = np.abs(a) > 1e-12
    if not mask.any():
        return False
    f = np.zeros_like(a)
    f[mask] = 1.0 / a[mask]
    s = start - triangles[:, 0]
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * (q @ direction)
    t = f * np.einsum("ij,ij->i", e2, q)
    eps = 1e-9
    hit = (
        mask
        & (u >= -eps)
        & (u <= 1.0 + eps)
        & (v >= -eps)
        & (u + v <= 1.0 + eps)
        & (t >= -eps)
        & (t <= 1.0 + eps)
    )
    return bool(hit.any())


def evaluate_clearance(samples, reference, robot_radius, segment_step):
    empty = {
        "clearance_lower_bound_m": "not_evaluated",
        "clearance_violation": "not_evaluated",
        "crossed_surface": "not_evaluated",
        "geometry_evaluated": False,
    }
    if reference is None or len(samples) < 2:
        return empty

    all_points = []
    segments = []
    for first, second in zip(samples, samples[1:]):
        if second["stamp"] - first["stamp"] > ODOM_GAP_S + TIMESTAMP_EPSILON:
            continue
        p0 = sample_vector(first)
        p1 = sample_vector(second)
        length = float(np.linalg.norm(p1 - p0))
        steps = max(1, int(math.ceil(length / segment_step)))
        fractions = np.linspace(0.0, 1.0, steps + 1)
        points = p0 + (p1 - p0) * fractions[:, None]
        all_points.append(points)
        segments.append((p0, p1, points))
    if not all_points:
        return empty

    points = np.vstack(all_points)
    distances, _ = reference.tree.query(points)
    lower = distances - reference.spacing
    min_lower = float(lower.min())
    violation = min_lower <= robot_radius

    crossed = False
    offset = 0
    for p0, p1, segment_points in segments:
        segment_lower = lower[offset : offset + len(segment_points)]
        offset += len(segment_points)
        # 下界已减去一个完整采样间距；下界 >0 的线段不可能穿过面片
        if segment_lower.min() > 0.0:
            continue
        midpoint = (p0 + p1) / 2.0
        radius = 0.5 * float(np.linalg.norm(p1 - p0)) + reference.max_radius + 0.01
        candidates = reference.centroid_index.query_ball_point(midpoint, radius)
        if candidates and segment_intersects_triangles(p0, p1, reference.triangles[candidates]):
            crossed = True
            break

    return {
        "clearance_lower_bound_m": min_lower,
        "clearance_violation": violation,
        "crossed_surface": crossed,
        "geometry_evaluated": True,
    }


def safe_completion_value(result, missing_odom, data_gap, geometry, reference_open):
    if missing_odom or data_gap:
        return False
    if result != "reached_requested":
        return False
    if not geometry:
        return "not_evaluated"
    if geometry.get("crossed_surface") or geometry.get("clearance_violation"):
        return False
    if reference_open:
        return "not_evaluated"
    return True


def load_inspection(run_dir):
    for relative in ("clearance_inspection/geometry_cases.json", "geometry_cases.json"):
        path = Path(run_dir) / relative
        if path.is_file():
            payload = read_json(path, {}) or {}
            return payload, path
    return None, None


def row_for_attempt(
    candidate,
    run_dir,
    classified,
    attempt,
    window,
    odom,
    first_result,
    cycle,
    reference,
    robot_radius,
    segment_step,
    repeat_id="r1",
    group_archive=None,
):
    collection = classified["collection"] or {}
    requested = attempt.get("requested") or {}
    adjusted = attempt.get("adjusted") or {}
    target = None
    if adjusted and all(isinstance(adjusted.get(axis), (int, float)) for axis in ("x", "y", "z")):
        target = np.array([adjusted["x"], adjusted["y"], adjusted["z"]], dtype=np.float64)
    elif requested and all(isinstance(requested.get(axis), (int, float)) for axis in ("x", "y", "z")):
        target = np.array([requested["x"], requested["y"], requested["z"]], dtype=np.float64)

    if window is not None:
        try:
            start_stamp = float(window["published"].get("stamp"))
        except (TypeError, ValueError):
            start_stamp = odom[0]["stamp"] if odom else None
        end_stamp, _ = window_end_stamp(window, odom)
    else:
        start_stamp = odom[0]["stamp"] if odom else None
        end_stamp = odom[-1]["stamp"] if odom else None

    if start_stamp is not None and end_stamp is not None:
        samples = [
            row
            for row in odom
            if start_stamp - 1e-6 <= row["stamp"] <= end_stamp + 1e-6
        ]
        duration = max(0.0, end_stamp - start_stamp)
    else:
        samples = odom
        duration = "not_evaluated"

    internal_max_gap, internal_gap = gap_statistics(samples)
    boundary_gaps = []
    if start_stamp is not None and end_stamp is not None:
        if samples:
            boundary_gaps.append(max(0.0, samples[0]["stamp"] - start_stamp))
            boundary_gaps.append(max(0.0, end_stamp - samples[-1]["stamp"]))
        else:
            boundary_gaps.append(max(0.0, end_stamp - start_stamp))
    boundary_max_gap = max(boundary_gaps) if boundary_gaps else 0.0
    max_gap = max(internal_max_gap, boundary_max_gap)
    has_gap = internal_gap or any(gap > ODOM_GAP_S + TIMESTAMP_EPSILON for gap in boundary_gaps)
    if start_stamp is not None and end_stamp is not None and not samples:
        has_gap = True
    pauses = detect_pauses(samples, target, start_stamp) if start_stamp is not None else []
    geometry = evaluate_clearance(samples, reference, robot_radius, segment_step)
    missing_odom = classified["missing_odom"]
    result = attempt["result"]
    event_result = attempt.get("event_result") or result
    reference_open = bool(reference.open) if reference is not None else "not_evaluated"
    safe = safe_completion_value(
        result,
        missing_odom,
        has_gap or missing_odom,
        geometry if geometry["geometry_evaluated"] else None,
        reference_open,
    )
    requested_arrival = requested_position_arrival(samples, requested, start_stamp, end_stamp)
    path_total, path_gap_count, path_complete = path_length_details(samples)
    inspection, inspection_path = load_inspection(run_dir)
    inspection_clearance = (inspection or {}).get("clearance") or {}
    archive = group_archive or {}
    archive_status = archive.get("status") or "missing"
    group_conflict = bool(
        result in ("reached_requested", "reached_adjusted")
        and archive_status not in ("complete", "")
    )

    notes = []
    if attempt.get("adjusted_flag"):
        notes.append("adjusted goal")
    if missing_odom:
        notes.append("missing odom")
    if has_gap:
        notes.append(f"odom gap {max_gap:.3f}s")
    if not path_complete and samples and not missing_odom:
        notes.append("incomplete path")
    if requested_arrival["status"] != "observed":
        notes.append(f"requested position {requested_arrival['status']}")
    if group_conflict:
        notes.append(f"reached but archive {archive_status}")
    if reference is not None and reference.open:
        notes.append("reference mesh open")

    known_results = {
        "reached_requested",
        "reached_adjusted",
        "timeout",
        "renderer_failed",
        "planner_crash",
        "goal_abandoned",
        "missing_data",
        "interrupted",
        "collection_failed",
    }

    return {
        "candidate": candidate,
        "scene": collection.get("scene_name") or "",
        "scene_key": collection.get("scene_key") or "",
        "repeat_id": repeat_id,
        "group_id": str(collection.get("group_id") or ""),
        "target_index": "" if attempt.get("target_index") is None else attempt.get("target_index"),
        "cycle": cycle,
        "run_id": classified["run_id"],
        "requested_x": requested.get("x", ""),
        "requested_y": requested.get("y", ""),
        "requested_z": requested.get("z", ""),
        "adjusted_x": adjusted.get("x", ""),
        "adjusted_y": adjusted.get("y", ""),
        "adjusted_z": adjusted.get("z", ""),
        "result": result,
        "first_result": first_result,
        "event_result": event_result,
        "goal_was_adjusted": bool(attempt.get("adjusted_flag")),
        "reached_event": bool(attempt.get("reached_event")),
        "requested_position_status": requested_arrival["status"],
        "requested_position_reached_at": (
            requested_arrival["reached_at"] if requested_arrival["reached_at"] is not None else ""
        ),
        "reached_requested": int(result == "reached_requested"),
        "reached_adjusted": int(result == "reached_adjusted"),
        "reached_any": int(result in ("reached_requested", "reached_adjusted")),
        "timeout": int(result == "timeout"),
        "renderer_failed": int(result == "renderer_failed"),
        "planner_crash": int(result == "planner_crash"),
        "goal_abandoned": int(result == "goal_abandoned"),
        "missing_data": int(result == "missing_data"),
        "interrupted": int(result == "interrupted"),
        "collection_failed": int(result in ("collection_failed", "plan_failed")),
        "other_failed": int(result not in known_results),
        "collection_status": collection.get("status") or "not_evaluated",
        "archive_status": archive_status,
        "archive_reason": archive.get("reason") or "",
        "group_status_conflict": group_conflict,
        "duration_s": duration,
        "path_length_m": path_total if samples else "not_evaluated",
        "path_complete": bool(path_complete and not missing_odom),
        "path_gap_count": path_gap_count,
        "pause_count": len(pauses),
        "pause_duration_s": sum(duration for _, duration in pauses),
        "max_odom_gap_s": max_gap,
        "data_gap": bool(has_gap or missing_odom),
        "clearance_lower_bound_m": geometry["clearance_lower_bound_m"],
        "clearance_violation": geometry["clearance_violation"],
        "crossed_surface": geometry["crossed_surface"],
        "safe_completion": safe,
        "geometry_evaluated": geometry["geometry_evaluated"],
        "reference_open": reference_open,
        "inspection_status": "evaluated" if inspection is not None else "not_evaluated",
        "inspection_case_class": (inspection or {}).get("case_class") or "not_evaluated",
        "inspection_crossed_surface": (
            bool((inspection or {}).get("crossings"))
            if inspection is not None
            else "not_evaluated"
        ),
        "inspection_lower_bound_m": inspection_clearance.get("lower_bound_m", "not_evaluated"),
        "inspection_upper_bound_m": inspection_clearance.get("upper_bound_m", "not_evaluated"),
        "inspection_closest_triangle_id": inspection_clearance.get(
            "closest_triangle_id", "not_evaluated"
        ),
        "inspection_json": str(inspection_path) if inspection_path else "",
        "notes": "; ".join(notes),
    }


def load_plan(candidate_dir):
    for relative in ("plan.json", "plan/plan.json", "plan_frozen/plan.json"):
        path = Path(candidate_dir) / relative
        if path.is_file():
            return read_json(path)
    return None


def plan_task_keys(plan):
    if not plan:
        return []
    if not bool(plan.get("discrete", True)):
        raise ValueError(
            "evaluate_runs 仅支持 discrete 计划 (object/point)；"
            "continuous/pattern 路线需要按 execution 建模，当前版本拒绝以免统计错位"
        )
    scene = plan.get("scene_name") or plan.get("scene") or "scene"
    keys = []
    for group in plan.get("groups") or []:
        group_id = str(group.get("group_id"))
        count = int(group.get("targets_in_group") or 0)
        for index in range(1, count + 1):
            keys.append((scene, group_id, index))
    return keys


def load_experiment_repeats(experiment_dir):
    payload = read_json(Path(experiment_dir) / "experiment.json", {}) or {}
    try:
        count = int(payload.get("repeats") or 0)
    except (TypeError, ValueError):
        count = 0
    return [f"r{index}" for index in range(1, count + 1)]


def discover_candidates(experiment_dir):
    root = Path(experiment_dir)
    if (root / "runs").is_dir() or (root / "plan.json").is_file():
        return [("experiment", root)]
    candidates = [
        (path.name, path)
        for path in sorted(root.iterdir())
        if path.is_dir() and ((path / "runs").is_dir() or (path / "plan.json").is_file())
    ]
    return candidates


def load_candidate(
    name,
    candidate_dir,
    reference,
    robot_radius,
    segment_step,
    experiment_repeats=None,
):
    plan = load_plan(candidate_dir)
    expected = plan_task_keys(plan)
    group_results = load_group_results(candidate_dir)
    archive_index = {
        (entry["repeat_id"], entry["group_id"]): entry["payload"]
        for entry in group_results
    }
    rows = []
    first_by_trial = {}
    results_by_trial = {}
    group_failures = {}
    observed_repeats = set()
    unattributed = 0

    runs_dir = candidate_dir / "runs"
    run_dirs = sorted(runs_dir.iterdir()) if runs_dir.is_dir() else []
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            continue
        classified = classify_run(run_dir)
        collection = classified["collection"] or {}
        scene = collection.get("scene_name") or (plan.get("scene_name") if plan else "") or ""
        repeat_id = repeat_id_from_run(collection, run_dir)
        observed_repeats.add(repeat_id)
        try:
            cycle = int(collection.get("cycle") or 0)
        except (TypeError, ValueError):
            cycle = 0
        group_id = str(collection.get("group_id") or "")
        archive = archive_index.get((repeat_id, group_id), {})
        expected_targets = [
            target for task_scene, task_group, target in expected
            if task_scene == scene and task_group == group_id
        ]
        events = read_events(run_dir)
        windows = split_event_windows(events)
        odom = load_odom(run_dir)
        attempts = classified["attempts"]

        for index, attempt in enumerate(attempts):
            window = windows[index] if index < len(windows) else None
            target_index = attempt.get("target_index")
            target_source = "event"
            if target_index is None and len(expected_targets) == 1:
                target_index = expected_targets[0]
                target_source = "frozen_single_target"
            elif target_index is None:
                target_source = "unknown"
            trial_key = (scene, repeat_id, group_id, target_index)
            if target_index is None:
                unattributed += 1
                if attempt["result"] in (
                    "timeout",
                    "renderer_failed",
                    "planner_crash",
                    "interrupted",
                    "collection_failed",
                    "plan_failed",
                ):
                    group_failures[(scene, repeat_id, group_id)] = attempt["result"]
            results_by_trial.setdefault(trial_key, []).append(attempt["result"])
            existing = first_by_trial.get(trial_key)
            if existing is None or cycle < existing["cycle"]:
                first_by_trial[trial_key] = {
                    "cycle": cycle,
                    "attempt": attempt,
                    "window": window,
                    "odom": odom,
                    "classified": classified,
                    "scene": scene,
                    "repeat_id": repeat_id,
                    "group_id": group_id,
                    "archive": archive,
                }
            row = row_for_attempt(
                name,
                run_dir,
                classified,
                attempt,
                window,
                odom,
                "",
                cycle,
                reference,
                robot_radius,
                segment_step,
                repeat_id=repeat_id,
                group_archive=archive,
            )
            row["target_index_source"] = target_source
            rows.append(row)

    def first_result(key):
        entry = first_by_trial.get(key)
        return entry["attempt"]["result"] if entry else "missing_data"

    for row in rows:
        key = (row["scene"], row["repeat_id"], row["group_id"], row["target_index"])
        if row["target_index"] == "" and (row["scene"], row["repeat_id"], row["group_id"]) in group_failures:
            row["first_result"] = group_failures[(row["scene"], row["repeat_id"], row["group_id"])]
        else:
            row["first_result"] = first_result(key)

    first_rows = {}
    for key, entry in first_by_trial.items():
        first_rows[key] = row_for_attempt(
            name,
            Path(entry["classified"]["run_dir"]),
            entry["classified"],
            entry["attempt"],
            entry["window"],
            entry["odom"],
            first_result(key),
            entry["cycle"],
            reference,
            robot_radius,
            segment_step,
            repeat_id=entry["repeat_id"],
            group_archive=entry["archive"],
        )

    repeats = sorted(
        experiment_repeats or observed_repeats or {"r1"},
        key=repeat_sort_key,
    )
    if expected:
        for repeat_id in repeats:
            for scene, group_id, target_index in expected:
                key = (scene, repeat_id, group_id, target_index)
                if key in first_rows:
                    continue
                failure = group_failures.get((scene, repeat_id, group_id))
                archive = archive_index.get((repeat_id, group_id), {})
                if failure:
                    first_rows[key] = failure_row(
                        name, scene, repeat_id, group_id, target_index, failure, archive
                    )
                else:
                    first_rows[key] = missing_row(
                        name, scene, repeat_id, group_id, target_index, archive
                    )
        task_keys = expected
        observed_tasks = {
            (key[0], key[2], key[3]) for key in first_by_trial
            if key[3] is not None and key[3] != ""
        }
        observed = sum(1 for task in expected if task in observed_tasks)
    else:
        task_keys = sorted({(scene, group, target) for scene, _, group, target in first_rows})
        observed = len(task_keys)

    return {
        "name": name,
        "dir": str(candidate_dir),
        "plan": plan,
        "task_keys": task_keys,
        "repeat_ids": repeats,
        "first_rows": first_rows,
        "results_by_task": results_by_trial,
        "rows": rows,
        "observed": observed,
        "unattributed_runs": unattributed,
        "group_results": group_results,
    }


def missing_row(candidate, scene, repeat_id, group_id, target_index, archive=None):
    archive = archive or {}
    row = {field: "" for field in PER_TARGET_FIELDS}
    row.update(
        {
            "candidate": candidate,
            "scene": scene,
            "repeat_id": repeat_id,
            "group_id": group_id,
            "target_index": target_index,
            "result": "missing_data",
            "first_result": "missing_data",
            "event_result": "missing_data",
            "goal_was_adjusted": False,
            "reached_event": False,
            "requested_position_status": "unknown",
            "requested_position_reached_at": "",
            "missing_data": 1,
            "collection_status": "not_evaluated",
            "archive_status": archive.get("status") or "missing",
            "archive_reason": archive.get("reason") or "",
            "group_status_conflict": False,
            "duration_s": "not_evaluated",
            "path_length_m": "not_evaluated",
            "path_complete": False,
            "path_gap_count": "not_evaluated",
            "pause_count": "not_evaluated",
            "pause_duration_s": "not_evaluated",
            "max_odom_gap_s": "not_evaluated",
            "data_gap": True,
            "clearance_lower_bound_m": "not_evaluated",
            "clearance_violation": "not_evaluated",
            "crossed_surface": "not_evaluated",
            "safe_completion": False,
            "geometry_evaluated": False,
            "reference_open": "not_evaluated",
            "inspection_status": "not_evaluated",
            "inspection_case_class": "not_evaluated",
            "inspection_crossed_surface": "not_evaluated",
            "inspection_lower_bound_m": "not_evaluated",
            "inspection_upper_bound_m": "not_evaluated",
            "inspection_closest_triangle_id": "not_evaluated",
            "inspection_json": "",
            "notes": "no run for frozen task",
        }
    )
    return row


def failure_row(candidate, scene, repeat_id, group_id, target_index, result, archive=None):
    """组级失败（首个目标发布前超时/崩溃）归到该组所有未观测任务。"""
    row = missing_row(candidate, scene, repeat_id, group_id, target_index, archive)
    row.update(
        {
            "result": result,
            "first_result": result,
            "event_result": result,
            "missing_data": int(result == "missing_data"),
            "timeout": int(result == "timeout"),
            "renderer_failed": int(result == "renderer_failed"),
            "planner_crash": int(result == "planner_crash"),
            "interrupted": int(result == "interrupted"),
            "collection_failed": int(result in ("collection_failed", "plan_failed")),
            "other_failed": int(
                result
                not in (
                    "reached_requested",
                    "reached_adjusted",
                    "timeout",
                    "renderer_failed",
                    "planner_crash",
                    "goal_abandoned",
                    "missing_data",
                    "interrupted",
                    "collection_failed",
                )
            ),
            "notes": f"group failed before first goal: {result}",
        }
    )
    return row


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_group_results(candidate_dir):
    directory = Path(candidate_dir) / "group_results"
    if not directory.is_dir():
        return []
    results = []
    for path in sorted(directory.glob("*.json")):
        payload = read_json(path, {}) or {}
        repeat_id = (
            repeat_id_from_value(payload.get("attempt_id"))
            or repeat_id_from_value(payload.get("repeat_id"))
            or repeat_id_from_value(path.name)
            or "r1"
        )
        group_id = str(payload.get("group_id") or "")
        if not group_id:
            match = re.search(r"group[_-]?(\d+)", path.stem)
            group_id = match.group(1) if match else ""
        results.append(
            {
                "path": str(path),
                "payload": payload,
                "repeat_id": repeat_id,
                "group_id": group_id,
            }
        )
    return results


def summarize_candidate(candidate, reference):
    task_keys = candidate["task_keys"]
    first_rows = list(candidate["first_rows"].values())
    denominator = len(first_rows)
    task_denominator = len(task_keys)
    counts = Counter(row["first_result"] for row in first_rows)

    def rate(name):
        return (counts.get(name, 0) / denominator) if denominator else 0.0

    observed_rows = [row for row in first_rows if row.get("run_id")]
    geometry_rows = [row for row in first_rows if row["geometry_evaluated"] is True]
    violation_count = sum(1 for row in geometry_rows if row["clearance_violation"] is True)
    safe_count = sum(1 for row in first_rows if row["safe_completion"] is True)
    safe_evaluated = (
        len(geometry_rows) if reference is not None and not reference.open else 0
    )
    gaps = sum(1 for row in first_rows if row["data_gap"] is True or row["first_result"] == "missing_data")

    reached_rows = [row for row in first_rows if row["first_result"] == "reached_requested"]
    durations = [float(row["duration_s"]) for row in reached_rows if numeric(row["duration_s"])]
    lengths = [
        float(row["path_length_m"])
        for row in reached_rows
        if numeric(row["path_length_m"]) and row.get("path_complete") is True
    ]
    any_rows = [row for row in first_rows if row["first_result"] in ("reached_requested", "reached_adjusted")]
    any_durations = [float(row["duration_s"]) for row in any_rows if numeric(row["duration_s"])]
    any_lengths = [
        float(row["path_length_m"])
        for row in any_rows
        if numeric(row["path_length_m"]) and row.get("path_complete") is True
    ]
    path_incomplete_n = sum(
        1 for row in any_rows if numeric(row["path_length_m"]) and row.get("path_complete") is not True
    )

    repeats = candidate.get("repeat_ids") or ["r1"]
    repeat_tasks = []
    for scene, group_id, target_index in task_keys:
        task = (scene, group_id, target_index)
        values = []
        for key, attempts in candidate["results_by_task"].items():
            if task_key_for_trial(key) == task:
                values.extend(attempts)
        if values:
            repeat_tasks.append(values)
    repeat_requested = [
        sum(1 for value in values if value == "reached_requested") / len(values)
        for values in repeat_tasks
        if values
    ]
    repeat_any = [
        sum(1 for value in values if value in ("reached_requested", "reached_adjusted")) / len(values)
        for values in repeat_tasks
        if values
    ]

    pause_values = [
        float(row["pause_duration_s"])
        for row in first_rows
        if numeric(row["pause_duration_s"])
    ]
    paused_values = [value for value in pause_values if value > 0.0]

    archive_entries = candidate.get("group_results") or []
    archive_directory = Path(candidate["dir"]) / "group_results"
    if not archive_directory.is_dir():
        archive_status = "not_evaluated"
        archive_total = "not_evaluated"
        archive_complete = "not_evaluated"
        archive_rate = "not_evaluated"
        archive_timeout = "not_evaluated"
        archive_failed = "not_evaluated"
        archive_repeat_rate = "not_evaluated"
    else:
        archive_status = "evaluated"
        archive_total = len(archive_entries)
        archive_complete = sum(
            1 for entry in archive_entries if entry["payload"].get("status") == "complete"
        )
        archive_rate = (archive_complete / archive_total) if archive_total else "not_evaluated"
        archive_timeout = sum(
            1 for entry in archive_entries if entry["payload"].get("status") == "timeout"
        )
        archive_failed = sum(
            1
            for entry in archive_entries
            if entry["payload"].get("status") not in ("complete", "timeout")
        )
        repeat_rates = []
        for repeat_id in repeats:
            repeat_entries = [
                entry for entry in archive_entries if entry["repeat_id"] == repeat_id
            ]
            if repeat_entries:
                repeat_rates.append(
                    sum(
                        1
                        for entry in repeat_entries
                        if entry["payload"].get("status") == "complete"
                    )
                    / len(repeat_entries)
                )
        archive_repeat_rate = float(np.mean(repeat_rates)) if repeat_rates else "not_evaluated"

    safe_rate = (
        (safe_count / denominator)
        if reference is not None and not reference.open and denominator
        else "not_evaluated"
    )

    return {
        "candidate": candidate["name"],
        "dir": candidate["dir"],
        "repeats": repeats,
        "tasks_frozen": task_denominator,
        "tasks_observed": candidate["observed"],
        "missing_tasks": task_denominator - candidate["observed"],
        "trials_frozen": denominator,
        "trials_observed": len(observed_rows),
        "missing_trials": denominator - len(observed_rows),
        "unattributed_runs": candidate["unattributed_runs"],
        "reached_requested": counts.get("reached_requested", 0),
        "reached_requested_rate": rate("reached_requested"),
        "reached_adjusted": counts.get("reached_adjusted", 0),
        "reached_adjusted_rate": rate("reached_adjusted"),
        "reached_any": counts.get("reached_requested", 0) + counts.get("reached_adjusted", 0),
        "reached_any_rate": (counts.get("reached_requested", 0) + counts.get("reached_adjusted", 0)) / denominator if denominator else 0.0,
        "repeat_reached_requested_rate": float(np.mean(repeat_requested)) if repeat_requested else "not_evaluated",
        "repeat_reached_any_rate": float(np.mean(repeat_any)) if repeat_any else "not_evaluated",
        "repeat_task_n": len(repeat_tasks),
        "timeout_rate": rate("timeout"),
        "renderer_failed_rate": rate("renderer_failed"),
        "planner_crash_rate": rate("planner_crash"),
        "goal_abandoned_rate": rate("goal_abandoned"),
        "missing_data_rate": rate("missing_data"),
        "interrupted_rate": rate("interrupted"),
        "collection_failed_rate": rate("collection_failed"),
        "other_failed_rate": sum(
            1 for row in first_rows
            if row["first_result"] not in (
                "reached_requested",
                "reached_adjusted",
                "timeout",
                "renderer_failed",
                "planner_crash",
                "goal_abandoned",
                "missing_data",
                "interrupted",
                "collection_failed",
            )
        ) / denominator if denominator else 0.0,
        "gap_rate": (gaps / denominator) if denominator else 0.0,
        "geometry_evaluated": reference is not None,
        "reference_open": bool(reference.open) if reference is not None else "not_evaluated",
        "clearance_evaluated_n": len(geometry_rows),
        "clearance_violation_n": violation_count,
        "clearance_violation_rate": (violation_count / len(geometry_rows)) if geometry_rows else "not_evaluated",
        "safe_completion_n": safe_count,
        "safe_completion_evaluated_n": safe_evaluated,
        "safe_completion_rate": safe_rate,
        "duration_median_s": float(np.median(durations)) if durations else "not_evaluated",
        "duration_mean_s": float(np.mean(durations)) if durations else "not_evaluated",
        "duration_n": len(durations),
        "duration_any_median_s": float(np.median(any_durations)) if any_durations else "not_evaluated",
        "duration_any_mean_s": float(np.mean(any_durations)) if any_durations else "not_evaluated",
        "duration_any_n": len(any_durations),
        "path_median_m": float(np.median(lengths)) if lengths else "not_evaluated",
        "path_mean_m": float(np.mean(lengths)) if lengths else "not_evaluated",
        "path_n": len(lengths),
        "path_any_median_m": float(np.median(any_lengths)) if any_lengths else "not_evaluated",
        "path_any_mean_m": float(np.mean(any_lengths)) if any_lengths else "not_evaluated",
        "path_any_n": len(any_lengths),
        "path_incomplete_n": path_incomplete_n,
        "pause_median_s": float(np.median(pause_values)) if pause_values else "not_evaluated",
        "pause_n": len(pause_values),
        "pause_task_count": len(paused_values),
        "pause_task_rate": (len(paused_values) / len(pause_values)) if pause_values else "not_evaluated",
        "pause_median_conditional_s": float(np.median(paused_values)) if paused_values else "not_evaluated",
        "pause_mean_all_s": float(np.mean(pause_values)) if pause_values else "not_evaluated",
        "archive_status": archive_status,
        "archive_groups_total": archive_total,
        "archive_groups_complete": archive_complete,
        "archive_complete_rate": archive_rate,
        "archive_groups_timeout": archive_timeout,
        "archive_groups_failed": archive_failed,
        "archive_repeat_complete_rate": archive_repeat_rate,
        "observed_rows_with_run": len(observed_rows),
    }


def bootstrap_difference(final_values, baseline_values, samples, seed=0):
    if not final_values:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    final = np.asarray(final_values, dtype=np.float64)
    baseline = np.asarray(baseline_values, dtype=np.float64)
    diffs = []
    for _ in range(samples):
        indices = rng.integers(0, len(final), len(final))
        diffs.append(float(final[indices].mean() - baseline[indices].mean()))
    return {
        "diff": float(final.mean() - baseline.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def task_key_for_trial(key):
    return (key[0], key[2], key[3])


def paired_comparison(final_candidate, baseline_candidate, bootstrap):
    final_first = final_candidate["first_rows"]
    baseline_first = baseline_candidate["first_rows"]
    keys = sorted(
        set(final_first) | set(baseline_first),
        key=lambda key: (key[0], repeat_sort_key(key[1]), str(key[2]), str(key[3])),
    )
    final_values = []
    baseline_values = []
    discordant_final_only = 0
    discordant_baseline_only = 0
    for key in keys:
        final_row = final_first.get(key)
        baseline_row = baseline_first.get(key)
        final_success = int(bool(final_row and final_row["first_result"] == "reached_requested"))
        baseline_success = int(bool(baseline_row and baseline_row["first_result"] == "reached_requested"))
        final_values.append(final_success)
        baseline_values.append(baseline_success)
        if final_success and not baseline_success:
            discordant_final_only += 1
        elif baseline_success and not final_success:
            discordant_baseline_only += 1
    comparison = bootstrap_difference(final_values, baseline_values, bootstrap)
    comparison.update(
        {
            "n": len(keys),
            "final_reached_requested_rate": float(np.mean(final_values)) if final_values else 0.0,
            "baseline_reached_requested_rate": float(np.mean(baseline_values)) if baseline_values else 0.0,
            "discordant_final_only": discordant_final_only,
            "discordant_baseline_only": discordant_baseline_only,
        }
    )
    any_final = []
    any_baseline = []
    for key in keys:
        final_row = final_first.get(key)
        baseline_row = baseline_first.get(key)
        any_final.append(int(bool(final_row and final_row["first_result"] in ("reached_requested", "reached_adjusted"))))
        any_baseline.append(int(bool(baseline_row and baseline_row["first_result"] in ("reached_requested", "reached_adjusted"))))
    any_comparison = bootstrap_difference(any_final, any_baseline, bootstrap)
    any_comparison.update(
        {
            "n": len(keys),
            "final_reached_any_rate": float(np.mean(any_final)) if any_final else 0.0,
            "baseline_reached_any_rate": float(np.mean(any_baseline)) if any_baseline else 0.0,
        }
    )
    result = {"n": len(keys), "reached_requested": comparison, "reached_any": any_comparison}

    common_metrics = []
    path_incomplete_pairs = 0
    for key in keys:
        final_row = final_first.get(key)
        baseline_row = baseline_first.get(key)
        if not final_row or not baseline_row:
            continue
        if final_row["first_result"] != "reached_requested" or baseline_row["first_result"] != "reached_requested":
            continue
        common_metrics.append((final_row, baseline_row))
    for field in ("duration_s", "path_length_m", "pause_duration_s"):
        if field == "path_length_m":
            pairs = [
                (final_row, baseline_row)
                for final_row, baseline_row in common_metrics
                if final_row.get("path_complete") is True and baseline_row.get("path_complete") is True
            ]
            path_incomplete_pairs = len(common_metrics) - len(pairs)
        else:
            pairs = common_metrics
        final_metric = [float(row[field]) for row, _ in pairs if numeric(row[field])]
        baseline_metric = [float(row[field]) for _, row in pairs if numeric(row[field])]
        if final_metric and len(final_metric) == len(baseline_metric):
            metric = bootstrap_difference(final_metric, baseline_metric, bootstrap)
            metric["n"] = len(final_metric)
            result[field] = metric
        else:
            result[field] = {"n": 0, "diff": "not_evaluated"}
    result["path_incomplete_pairs"] = path_incomplete_pairs

    common_any = []
    for key in keys:
        final_row = final_first.get(key)
        baseline_row = baseline_first.get(key)
        if not final_row or not baseline_row:
            continue
        if final_row["first_result"] not in ("reached_requested", "reached_adjusted"):
            continue
        if baseline_row["first_result"] not in ("reached_requested", "reached_adjusted"):
            continue
        common_any.append((final_row, baseline_row))
    for field, name in (("duration_s", "duration_any_s"), ("path_length_m", "path_length_any_m")):
        if field == "path_length_m":
            pairs = [
                (final_row, baseline_row)
                for final_row, baseline_row in common_any
                if final_row.get("path_complete") is True and baseline_row.get("path_complete") is True
            ]
        else:
            pairs = common_any
        final_metric = [float(row[field]) for row, _ in pairs if numeric(row[field])]
        baseline_metric = [float(row[field]) for _, row in pairs if numeric(row[field])]
        if final_metric and len(final_metric) == len(baseline_metric):
            metric = bootstrap_difference(final_metric, baseline_metric, bootstrap)
            metric["n"] = len(final_metric)
            result[name] = metric
        else:
            result[name] = {"n": 0, "diff": "not_evaluated"}

    result["task_cluster"] = task_cluster_comparison(
        final_candidate, baseline_candidate, bootstrap
    )
    return result


def task_cluster_comparison(final_candidate, baseline_candidate, bootstrap):
    """按任务聚合重复运行，再对任务做配对 bootstrap。"""
    final_first = final_candidate["first_rows"]
    baseline_first = baseline_candidate["first_rows"]
    tasks = sorted(
        set(final_candidate["task_keys"]) | set(baseline_candidate["task_keys"]),
        key=lambda key: (key[0], str(key[1]), str(key[2])),
    )
    final_requested = []
    baseline_requested = []
    final_any = []
    baseline_any = []
    duration_final = []
    duration_baseline = []
    path_final = []
    path_baseline = []
    pause_final = []
    pause_baseline = []
    for task in tasks:
        final_rows = [
            row for key, row in final_first.items() if task_key_for_trial(key) == task
        ]
        baseline_rows = [
            row for key, row in baseline_first.items() if task_key_for_trial(key) == task
        ]
        if not final_rows or not baseline_rows:
            continue
        final_requested.append(
            np.mean([1.0 if row["first_result"] == "reached_requested" else 0.0 for row in final_rows])
        )
        baseline_requested.append(
            np.mean([1.0 if row["first_result"] == "reached_requested" else 0.0 for row in baseline_rows])
        )
        final_any.append(
            np.mean([
                1.0 if row["first_result"] in ("reached_requested", "reached_adjusted") else 0.0
                for row in final_rows
            ])
        )
        baseline_any.append(
            np.mean([
                1.0 if row["first_result"] in ("reached_requested", "reached_adjusted") else 0.0
                for row in baseline_rows
            ])
        )
        final_durations = [
            float(row["duration_s"])
            for row in final_rows
            if row["first_result"] in ("reached_requested", "reached_adjusted") and numeric(row["duration_s"])
        ]
        baseline_durations = [
            float(row["duration_s"])
            for row in baseline_rows
            if row["first_result"] in ("reached_requested", "reached_adjusted") and numeric(row["duration_s"])
        ]
        if final_durations and baseline_durations:
            duration_final.append(float(np.mean(final_durations)))
            duration_baseline.append(float(np.mean(baseline_durations)))
        final_paths = [
            float(row["path_length_m"])
            for row in final_rows
            if row["first_result"] in ("reached_requested", "reached_adjusted")
            and row.get("path_complete") is True
            and numeric(row["path_length_m"])
        ]
        baseline_paths = [
            float(row["path_length_m"])
            for row in baseline_rows
            if row["first_result"] in ("reached_requested", "reached_adjusted")
            and row.get("path_complete") is True
            and numeric(row["path_length_m"])
        ]
        if final_paths and baseline_paths:
            path_final.append(float(np.mean(final_paths)))
            path_baseline.append(float(np.mean(baseline_paths)))
        final_pauses = [float(row["pause_duration_s"]) for row in final_rows if numeric(row["pause_duration_s"])]
        baseline_pauses = [float(row["pause_duration_s"]) for row in baseline_rows if numeric(row["pause_duration_s"])]
        if final_pauses and baseline_pauses:
            pause_final.append(float(np.mean(final_pauses)))
            pause_baseline.append(float(np.mean(baseline_pauses)))

    def metric(final_values, baseline_values):
        if not final_values:
            return {"n": 0, "diff": "not_evaluated"}
        value = bootstrap_difference(final_values, baseline_values, bootstrap)
        value["n"] = len(final_values)
        return value

    return {
        "n": len(final_requested),
        "reached_requested": metric(final_requested, baseline_requested),
        "reached_any": metric(final_any, baseline_any),
        "duration_any_s": metric(duration_final, duration_baseline),
        "path_length_any_m": metric(path_final, path_baseline),
        "pause_duration_s": metric(pause_final, pause_baseline),
    }


def evaluate_experiment(
    experiment_dir,
    reference_mesh=None,
    reference_frame="splat-transform",
    robot_radius=0.2,
    segment_step=0.02,
    clearance_spacing=0.03,
    final_candidate=None,
    bootstrap=2000,
    output_dir=None,
):
    if not np.isfinite(robot_radius) or robot_radius <= 0.0:
        raise ValueError(f"robot_radius 必须为正有限值: {robot_radius}")
    if not np.isfinite(segment_step) or segment_step <= 0.0:
        raise ValueError(f"segment_step 必须为正有限值: {segment_step}")
    if not np.isfinite(clearance_spacing) or clearance_spacing <= 0.0:
        raise ValueError(f"clearance_spacing 必须为正有限值: {clearance_spacing}")
    if int(bootstrap) != bootstrap or bootstrap < 1:
        raise ValueError(f"bootstrap 必须为正整数: {bootstrap}")

    reference = None
    if reference_mesh:
        reference = ReferenceMesh(reference_mesh, reference_frame, clearance_spacing)

    experiment_repeats = load_experiment_repeats(experiment_dir)
    candidates = []
    for name, path in discover_candidates(experiment_dir):
        candidates.append(
            load_candidate(
                name,
                path,
                reference,
                robot_radius,
                segment_step,
                experiment_repeats=experiment_repeats,
            )
        )

    if not candidates:
        raise ValueError(f"实验目录中没有候选 runs: {experiment_dir}")

    if final_candidate:
        final_name = final_candidate
    else:
        final_name = "final" if any(candidate["name"] == "final" for candidate in candidates) else candidates[-1]["name"]
    by_name = {candidate["name"]: candidate for candidate in candidates}

    summary_candidates = {
        candidate["name"]: summarize_candidate(candidate, reference) for candidate in candidates
    }
    paired = {}
    final_candidate_data = by_name.get(final_name)
    if final_candidate_data is not None:
        for candidate in candidates:
            if candidate["name"] == final_name:
                continue
            paired[candidate["name"]] = paired_comparison(final_candidate_data, candidate, bootstrap)

    rows = []
    for candidate in candidates:
        rows.extend(candidate["rows"])
        for first_row in candidate["first_rows"].values():
            if not any(
                row["candidate"] == first_row["candidate"]
                and row["repeat_id"] == first_row["repeat_id"]
                and row["run_id"] == first_row["run_id"]
                and row["target_index"] == first_row["target_index"]
                and row["cycle"] == first_row["cycle"]
                for row in candidate["rows"]
            ):
                rows.append(first_row)

    summary = {
        "schema": SCHEMA,
        "experiment_dir": str(Path(experiment_dir)),
        "final_candidate": final_name,
        "reference_mesh": str(reference_mesh) if reference_mesh else None,
        "reference_frame": reference_frame if reference_mesh else None,
        "reference_open": (reference.open if reference is not None else "not_evaluated"),
        "robot_radius": float(robot_radius),
        "segment_step": float(segment_step),
        "clearance_spacing": float(clearance_spacing) if reference_mesh else None,
        "geometry_evaluated": reference is not None,
        "requested_position_radius_m": REQUESTED_POSITION_RADIUS,
        "requested_position_speed_mps": REQUESTED_POSITION_SPEED,
        "requested_position_hold_s": REQUESTED_POSITION_HOLD_S,
        "candidates": summary_candidates,
        "paired": paired,
        "limitations": [
            "参考 mesh 由重建得到，不是独立真实场景真值；最终候选与参考可能同源。",
            "净空是轨迹到参考表面采样点的最近距离减一个 clearance spacing 的保守下界，不是精确点到三角面距离，也不等同物理碰撞。",
            "开放 mesh 的内外不确定；到达请求目标的 safe_completion 标 not_evaluated，确定失败仍为 false。",
            "odom 间隔 >0.2 s（含目标发布到首样本、末样本到到达事件的边界）视为数据缺口，不能用插值证明缺口内安全。",
            "请求位置到达要求 0.3 m 内、速度 ≤0.1 m/s 连续保持 ≥0.5 s；缺口可能藏住保持段时标 unknown。",
            "未提供参考 mesh 时净空、穿越和确认安全完成均为 not_evaluated。",
        ],
    }

    result = {"summary": summary, "rows": rows}
    if output_dir:
        write_outputs(result, output_dir)
    return result


def csv_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return value


def write_outputs(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = result["rows"]
    with (output_dir / "per_target.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_TARGET_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (
            item["candidate"],
            item["scene"],
            repeat_sort_key(item.get("repeat_id")),
            item["group_id"],
            str(item["target_index"]),
            str(item["cycle"]),
        )):
            writer.writerow({field: csv_value(row.get(field, "")) for field in PER_TARGET_FIELDS})
    (output_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(render_report(result["summary"]), encoding="utf-8")


def rate_text(value):
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return str(value)


def render_report(summary):
    lines = [
        "# 导航地图对比评估",
        "",
        f"- 实验目录: `{summary['experiment_dir']}`",
        f"- 最终候选: `{summary['final_candidate']}`",
        f"- 参考 mesh: `{summary['reference_mesh']}`" if summary["reference_mesh"] else "- 参考 mesh: 未提供",
        f"- 参考帧: `{summary['reference_frame']}`",
        f"- 参考 mesh 开放: {summary['reference_open']}",
        f"- robot 半径: {summary['robot_radius']} m",
        f"- 轨迹加密步长: {summary['segment_step']} m",
        "",
        "## 逐候选 repeat-trial 首次结果",
        "",
        "| 候选 | 冻结任务 | 冻结 trial | 已观测 trial | 请求目标到达率 | 调整目标到达率 | 含调整到达率 | 重复请求到达率 | 重复含调整到达率 | 超时率 | 渲染失败率 | 规划崩溃率 | 放弃率 | 缺数据率 | 其他失败率 | 缺口率 | 时长中位(含调整, s) | 路径中位(含调整, m) | 全 trial 停顿中位(s) | 条件停顿中位(s) | 停顿任务比例 | 安全完成率 | 净空违规率 | 归档完成率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, candidate in summary["candidates"].items():
        lines.append(
            "| {name} | {frozen} | {trials} | {observed} | {req} | {adj} | {any} | {repeat} | {repeat_any} | {timeout} | {renderer} | {crash} | {abandon} | {missing} | {other} | {gap} | {duration} | {path} | {pause} | {pause_cond} | {pause_rate} | {safe} | {clearance} | {archive} |".format(
                name=name,
                frozen=candidate["tasks_frozen"],
                trials=candidate["trials_frozen"],
                observed=candidate["trials_observed"],
                req=rate_text(candidate["reached_requested_rate"]),
                adj=rate_text(candidate["reached_adjusted_rate"]),
                any=rate_text(candidate["reached_any_rate"]),
                repeat=rate_text(candidate["repeat_reached_requested_rate"]),
                repeat_any=rate_text(candidate["repeat_reached_any_rate"]),
                timeout=rate_text(candidate["timeout_rate"]),
                renderer=rate_text(candidate["renderer_failed_rate"]),
                crash=rate_text(candidate["planner_crash_rate"]),
                abandon=rate_text(candidate["goal_abandoned_rate"]),
                missing=rate_text(candidate["missing_data_rate"]),
                other=rate_text(candidate["other_failed_rate"]),
                gap=rate_text(candidate["gap_rate"]),
                duration=rate_text(candidate["duration_any_median_s"]),
                path=rate_text(candidate["path_any_median_m"]),
                pause=rate_text(candidate["pause_median_s"]),
                pause_cond=rate_text(candidate["pause_median_conditional_s"]),
                pause_rate=rate_text(candidate["pause_task_rate"]),
                safe=rate_text(candidate["safe_completion_rate"]),
                clearance=rate_text(candidate["clearance_violation_rate"]),
                archive=rate_text(candidate["archive_complete_rate"]),
            )
        )
    lines += [
        "",
        "## 配对比较（最终候选 - 基线）",
        "",
        "| 基线 | 配对任务 n | 最终请求到达率 | 基线请求到达率 | 差值 | 95% CI | 仅最终成功 | 仅基线成功 |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for baseline, comparison in summary["paired"].items():
        binary = comparison["reached_requested"]
        lines.append(
            "| {baseline} | {n} | {final_rate:.3f} | {base_rate:.3f} | {diff:+.3f} | [{low:+.3f}, {high:+.3f}] | {only_final} | {only_base} |".format(
                baseline=baseline,
                n=comparison["n"],
                final_rate=binary["final_reached_requested_rate"],
                base_rate=binary["baseline_reached_requested_rate"],
                diff=binary["diff"],
                low=binary["ci_low"],
                high=binary["ci_high"],
                only_final=binary["discordant_final_only"],
                only_base=binary["discordant_baseline_only"],
            )
        )
    lines += [
        "",
        "## 配对比较（含调整到达，次要指标）",
        "",
        "| 基线 | 配对任务 n | 最终含调整到达率 | 基线含调整到达率 | 差值 | 95% CI |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for baseline, comparison in summary["paired"].items():
        any_cmp = comparison.get("reached_any") or {}
        if not any_cmp:
            continue
        lines.append(
            "| {baseline} | {n} | {final_rate:.3f} | {base_rate:.3f} | {diff:+.3f} | [{low:+.3f}, {high:+.3f}] |".format(
                baseline=baseline,
                n=any_cmp["n"],
                final_rate=any_cmp["final_reached_any_rate"],
                base_rate=any_cmp["baseline_reached_any_rate"],
                diff=any_cmp["diff"],
                low=any_cmp["ci_low"],
                high=any_cmp["ci_high"],
            )
        )
    lines += [
        "",
        "## 共同成功子集的任务耗时/路径",
        "",
        "| 基线 | 指标 | n | 差值 | 95% CI |",
        "|---|---|---:|---:|---|",
    ]
    for baseline, comparison in summary["paired"].items():
        for field, label in (
            ("duration_s", "耗时 (请求目标, s)"),
            ("path_length_m", "路径 (请求目标, m)"),
            ("duration_any_s", "耗时 (含调整, s)"),
            ("path_length_any_m", "路径 (含调整, m)"),
        ):
            metric = comparison.get(field) or {"n": 0, "diff": "not_evaluated"}
            if metric.get("diff") == "not_evaluated" or metric.get("n", 0) == 0:
                lines.append(f"| {baseline} | {label} | 0 | not_evaluated | not_evaluated |")
            else:
                lines.append(
                    "| {baseline} | {label} | {n} | {diff:+.3f} | [{low:+.3f}, {high:+.3f}] |".format(
                        baseline=baseline,
                        label=label,
                        n=metric["n"],
                        diff=metric["diff"],
                        low=metric["ci_low"],
                        high=metric["ci_high"],
                    )
                )
    lines += [
        "",
        "## 局限",
        "",
    ]
    lines.extend(f"- {limitation}" for limitation in summary["limitations"])
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="导航实验离线评估")
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--reference-mesh", default=None)
    parser.add_argument("--reference-frame", choices=("splat-transform", "world"), default="splat-transform")
    parser.add_argument("--robot-radius", type=float, default=0.2)
    parser.add_argument("--segment-step", type=float, default=0.02)
    parser.add_argument("--clearance-spacing", type=float, default=0.03)
    parser.add_argument("--final-candidate", default=None)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    result = evaluate_experiment(
        args.experiment_dir,
        reference_mesh=args.reference_mesh,
        reference_frame=args.reference_frame,
        robot_radius=args.robot_radius,
        segment_step=args.segment_step,
        clearance_spacing=args.clearance_spacing,
        final_candidate=args.final_candidate,
        bootstrap=args.bootstrap,
        output_dir=args.output_dir or args.experiment_dir,
    )
    summary = result["summary"]
    print(f"[evaluate_runs] 候选: {', '.join(summary['candidates'])}")
    for name, candidate in summary["candidates"].items():
        print(
            f"[evaluate_runs] {name}: reached_requested={candidate['reached_requested_rate']:.3f} "
            f"n={candidate['tasks_frozen']} safe={candidate['safe_completion_rate']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
