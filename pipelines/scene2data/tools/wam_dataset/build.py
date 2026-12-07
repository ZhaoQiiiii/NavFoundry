"""Build Phase 1 WAM training packages from closed raw recordings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .contract import (
    ACTION_HORIZON_S,
    DEPTH_HEIGHT,
    DEPTH_WIDTH,
    MODEL_CONTRACT,
    PROFILE,
    SCHEMA_VERSION,
    STATE_GOAL_DIM,
    WINDOW_FRAMES,
    WINDOW_OFFSETS_S,
    ContractError,
    validate_dataset,
)
from .trajectory import fit_action, previous_condition

ANCHOR_PERIOD_S = 0.2
MAX_DEPTH_ERROR_S = 0.04
MAX_STATE_ERROR_S = 0.02
MAX_DEPTH_M = 20.0
PREPROCESSING_REVISION = "scene2data-wam-export-v2"
MIN_VALID_AREA_WEIGHT = 0.5
MAX_INVALID_FRACTION = 0.5
MM_PER_M = 0.001
MOTION_WINDOW_S = 0.5
MIN_MOTION_POINTS = 4
SEGMENT_GAP_FACTOR = 1.5
SPLITS = ("train", "validation", "test")
SPLIT_RATIOS = (0.8, 0.9)


class BuildError(RuntimeError):
    """Raised when a recording cannot be converted."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


def preprocessing_metadata(config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "revision": PREPROCESSING_REVISION,
        "depth_crop": "center_to_5x3",
        "depth_resample": "area_coverage",
        "max_depth_m": MAX_DEPTH_M,
        "min_valid_area_weight": MIN_VALID_AREA_WEIGHT,
        "max_invalid_fraction": MAX_INVALID_FRACTION,
        "allow_legacy_assumed": config.get("allow_legacy_assumed", False),
    }


def _validate_config(config: Dict[str, Any]) -> None:
    value = config.get("allow_legacy_assumed", False)
    if not isinstance(value, bool):
        raise BuildError(
            "invalid_config", "allow_legacy_assumed must be a bool")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except ValueError as exc:
            raise BuildError("invalid_jsonl", "%s: %s" % (path, exc)) from exc
        if not isinstance(value, dict):
            raise BuildError("invalid_jsonl", "%s: row is not an object" % path)
        rows.append(value)
    return rows


def _stamp_ns(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BuildError("invalid_stamp", "%s must be a non-negative int" % label)
    return value


def _frame_depth_ns(frame: Dict[str, Any]) -> int:
    value = frame.get("depth_stamp_ns")
    if value is None:
        value = frame.get("state_stamp_ns")
    return _stamp_ns(value, "depth_stamp_ns")


def _frame_state_ns(frame: Dict[str, Any]) -> int:
    return _stamp_ns(frame.get("state_stamp_ns"), "state_stamp_ns")


def _frame_time(frame: Dict[str, Any]) -> float:
    return _frame_depth_ns(frame) / 1e9


def _load_recording(directory: Path) -> Dict[str, Any]:
    manifest_path = directory / "recording.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BuildError("invalid_recording", str(exc)) from exc
    if not isinstance(manifest, dict):
        raise BuildError("invalid_recording", "recording.json is not an object")
    return {
        "directory": directory,
        "manifest": manifest,
        "recording_id": str(manifest.get("recording_id") or directory.name),
        "closed": manifest.get("closed") is True,
        "status": manifest.get("status") or {},
        "metadata": manifest.get("metadata") or {},
        "goal_timeline": manifest.get("goal_timeline") or {},
        "frames": _read_jsonl(directory / "frames.jsonl"),
        "events": _read_jsonl(directory / "events.jsonl"),
    }


def _legacy_rows(path: Path) -> List[List[str]]:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.reader(handle):
            if not row or not row[0].strip():
                continue
            try:
                float(row[0])
            except ValueError:
                continue
            rows.append(row)
    return rows


def _legacy_scene(directory: Path) -> str:
    for ancestor in [directory] + list(directory.parents):
        if ancestor.name in ("point", "object"):
            scene = ancestor.parent.name
            if scene:
                return scene
    raise BuildError(
        "legacy_scene_unknown", "unknown legacy layout: %s" % directory)


def _legacy_goal_events(directory: Path) -> List[Dict[str, Any]]:
    rows = _legacy_rows(directory / "target_points.csv")
    events = []
    for index, row in enumerate(rows):
        if len(row) < 5:
            continue
        try:
            stamp = float(row[1])
            position = [float(row[2]), float(row[3]), float(row[4])]
        except ValueError:
            continue
        events.append({
            "event": "goal",
            "stamp_ns": int(round(stamp * 1e9)),
            "details": {
                "goal_id": "legacy_goal_%d" % (index + 1),
                "source": "raw",
                "position": position,
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "orientation_order": "xyzw",
            },
        })
    if not events:
        raise BuildError("legacy_missing_goal")
    return events


def _load_legacy(directory: Path) -> Dict[str, Any]:
    """Explicitly declared adapter for the pre-recording data.csv format."""
    data_path = directory / "data.csv"
    rows = _legacy_rows(data_path)
    if not rows:
        raise BuildError("legacy_empty")
    frames = []
    for index, row in enumerate(rows):
        if len(row) < 9:
            continue
        try:
            timestamp = float(row[0])
            position = [float(row[1]), float(row[2]), float(row[3])]
            orientation = [float(row[4]), float(row[5]),
                           float(row[6]), float(row[7])]
        except ValueError:
            continue
        rgb = row[8].strip()
        depth = row[9].strip() if len(row) > 9 else ""
        if rgb and "/" not in rgb:
            rgb = "images/front/" + rgb
        if depth and "/" not in depth:
            depth = "depth_images/front/" + depth
        frames.append({
            "frame_id": index,
            "rgb": rgb or None,
            "depth": depth or None,
            "rgb_stamp_ns": int(round(timestamp * 1e9)),
            "depth_stamp_ns": int(round(timestamp * 1e9)),
            "state_stamp_ns": int(round(timestamp * 1e9)),
            "render_pose_stamp_ns": int(round(timestamp * 1e9)),
            "state_source": "odom",
            "render_state_source": "legacy_csv",
            "render_pose_verified": False,
            "render_pose_verified_source": "legacy_assumed",
            "position": position,
            "orientation": orientation,
            "orientation_order": "xyzw",
            "velocity": None,
            "acceleration": None,
            "jerk": None,
            "valid": True,
            "sync_error_ns": 0,
        })
    if not frames:
        raise BuildError("legacy_empty")
    events = _legacy_goal_events(directory)
    scene = _legacy_scene(directory)
    return {
        "directory": directory,
        "manifest": {"closed": True, "legacy": True},
        "recording_id": "legacy_%s" % hashlib.sha1(
            str(directory).encode("utf-8")).hexdigest()[:12],
        "closed": True,
        "status": {"state": "closed"},
        "metadata": {
            "record_identity": {"scene": scene},
            "camera": {"source": "legacy_csv"},
            "v_cmd_mps": None,
            "phases": [1],
        },
        "goal_timeline": {"effective_goal_id": None},
        "frames": frames,
        "events": events,
    }


def _discover(source: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rejected = {
        "open_recording": 0,
        "invalid_recording": 0,
        "legacy_recording": 0,
    }
    candidates = []
    if (source / "recording.json").is_file():
        candidates = [source]
    else:
        candidates = sorted({path.parent for path in source.rglob("recording.json")})

    recordings = []
    for directory in candidates:
        try:
            recording = _load_recording(directory)
        except BuildError:
            rejected["invalid_recording"] += 1
            continue
        if not recording["closed"]:
            rejected["open_recording"] += 1
            continue
        status = recording.get("status") or {}
        if status.get("interrupted") is True \
                or status.get("state") not in (None, "closed"):
            rejected["interrupted_recording"] = rejected.get(
                "interrupted_recording", 0) + 1
            continue
        recordings.append(recording)

    legacy_dirs = sorted({
        path.parent for path in source.rglob("data.csv")
        if not (path.parent / "recording.json").is_file()
    })
    for directory in legacy_dirs:
        try:
            recordings.append(_load_legacy(directory))
            rejected["legacy_recording"] += 1
        except BuildError as exc:
            rejected["invalid_recording"] += 1
            rejected[exc.reason] = rejected.get(exc.reason, 0) + 1
    return recordings, rejected


def crop_box(width: int, height: int) -> Tuple[int, int, int, int]:
    target = DEPTH_WIDTH / DEPTH_HEIGHT
    if width / height > target:
        crop_w = max(1, min(width, int(round(height * target))))
        crop_h = height
    else:
        crop_w = width
        crop_h = max(1, min(height, int(round(width / target))))
    return (width - crop_w) // 2, (height - crop_h) // 2, crop_w, crop_h


def area_weights(source_size: int, output_size: int) -> np.ndarray:
    scale = source_size / output_size
    target_left = np.arange(output_size, dtype=np.float64) * scale
    source_left = np.arange(source_size, dtype=np.float64)
    overlap = np.maximum(
        0.0,
        np.minimum(target_left[:, None] + scale, source_left[None, :] + 1.0)
        - np.maximum(target_left[:, None], source_left[None, :]))
    return (overlap / scale).astype(np.float32)


def resize_to_net(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    x0, y0, crop_w, crop_h = crop_box(array.shape[1], array.shape[0])
    cropped = array[y0:y0 + crop_h, x0:x0 + crop_w]
    if cropped.shape == (DEPTH_HEIGHT, DEPTH_WIDTH):
        return cropped
    if crop_h % DEPTH_HEIGHT == 0 and crop_w % DEPTH_WIDTH == 0:
        step_y = crop_h // DEPTH_HEIGHT
        step_x = crop_w // DEPTH_WIDTH
        return cropped.reshape(
            DEPTH_HEIGHT, step_y, DEPTH_WIDTH, step_x).mean(
                axis=(1, 3), dtype=np.float32)
    weights_y = area_weights(crop_h, DEPTH_HEIGHT)
    weights_x = area_weights(crop_w, DEPTH_WIDTH)
    return (weights_y @ cropped @ weights_x.T).astype(np.float32)


def _load_depth(path: Path) -> Tuple[np.ndarray, float]:
    try:
        image = Image.open(path)
        array = np.asarray(image)
    except (OSError, ValueError) as exc:
        raise BuildError("depth_load_failed", "%s: %s" % (path, exc)) from exc
    if array.ndim == 3:
        array = array[:, :, 0]
    if array.ndim != 2:
        raise BuildError("depth_load_failed", "depth is not 2-D: %s" % path)

    if array.dtype == np.uint16:
        depth_m = array.astype(np.float32) * MM_PER_M
    elif np.issubdtype(array.dtype, np.floating):
        depth_m = array.astype(np.float32)
    else:
        raise BuildError(
            "unsupported_depth_dtype", "%s: %s" % (path, array.dtype))

    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    weighted = resize_to_net(np.where(valid, depth_m, 0.0))
    weight = resize_to_net(valid.astype(np.float32))
    depth_m = np.divide(
        weighted, weight,
        out=np.zeros_like(weighted), where=weight > 0.0)
    invalid = weight < MIN_VALID_AREA_WEIGHT
    depth_m[invalid] = MAX_DEPTH_M
    depth01 = np.clip(depth_m / MAX_DEPTH_M, 0.0, 1.0).astype(np.float32)
    return depth01, float(invalid.mean())


def _orientation_wxyz(frame: Dict[str, Any], render: bool = False) -> np.ndarray:
    key = "render_pose_orientation_wxyz" if render else "orientation_wxyz"
    value = frame.get(key)
    if value is None:
        ori_key = "render_pose_orientation" if render else "orientation"
        order_key = ("render_pose_orientation_order" if render
                     else "orientation_order")
        value = frame.get(ori_key)
        order = frame.get(order_key, "xyzw")
        if value is None:
            raise BuildError("missing_orientation")
        if order == "xyzw":
            value = [value[3], value[0], value[1], value[2]]
        elif order != "wxyz":
            raise BuildError("invalid_orientation_order")
    quat = np.asarray(value, dtype=np.float64)
    if quat.shape != (4,):
        raise BuildError("invalid_orientation")
    norm = float(np.linalg.norm(quat))
    if norm <= 0.0:
        raise BuildError("invalid_orientation")
    quat = quat / norm
    if quat[0] < 0.0:
        quat = -quat
    return quat


def _frame_pose(frame: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    position = frame.get("render_pose_position")
    if position is None:
        position = frame.get("position")
    if position is None:
        raise BuildError("missing_position")
    position_array = np.asarray(position, dtype=np.float64)
    if position_array.shape != (3,) or not np.all(np.isfinite(position_array)):
        raise BuildError("invalid_position")
    render = frame.get("render_pose_orientation") is not None \
        or frame.get("render_pose_orientation_wxyz") is not None
    return position_array, _orientation_wxyz(frame, render=render)


def _quat_to_rot(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _sync_ok(frame: Dict[str, Any]) -> bool:
    sync_ns = frame.get("sync_error_ns")
    if sync_ns is not None:
        return int(sync_ns) <= int(MAX_STATE_ERROR_S * 1e9)
    state_ns = frame.get("state_stamp_ns")
    depth_ns = frame.get("depth_stamp_ns")
    if state_ns is None or depth_ns is None:
        return False
    return abs(int(state_ns) - int(depth_ns)) <= int(MAX_STATE_ERROR_S * 1e9)


def render_pose_ok(frame: Dict[str, Any]) -> bool:
    return (
        frame.get("render_pose_verified") is True
        and frame.get("render_pose_stamp_ns") is not None
        and frame.get("render_pose_stamp_ns") == frame.get("state_stamp_ns")
    )


def _motion(candidates: Sequence[Dict[str, Any]], index: int,
            segment_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = candidates[index]["frame"]
    explicit = {
        "velocity": frame.get("velocity"),
        "acceleration": frame.get("acceleration"),
        "jerk": frame.get("jerk"),
    }
    if all(isinstance(value, (list, tuple)) for value in explicit.values()):
        return tuple(np.asarray(explicit[key], dtype=np.float64)
                     for key in ("velocity", "acceleration", "jerk"))

    anchor_time = candidates[index]["time"]
    window = [
        int(item) for item in segment_indices
        if anchor_time - MOTION_WINDOW_S <= candidates[int(item)]["time"]
        <= anchor_time + 1e-9
    ]
    if len(window) < MIN_MOTION_POINTS:
        raise BuildError("missing_state")
    times = np.asarray(
        [candidates[item]["time"] - anchor_time for item in window],
        dtype=np.float64)
    positions = np.asarray(
        [_frame_pose(candidates[item]["frame"])[0] for item in window],
        dtype=np.float64)
    degree = min(3, len(window) - 1)
    derivatives: Dict[str, List[float]] = {
        "velocity": [], "acceleration": [], "jerk": []}
    for axis in range(3):
        coeffs = np.polyfit(times, positions[:, axis], degree)
        first = np.polyder(coeffs, 1)
        second = np.polyder(coeffs, 2)
        third = np.polyder(coeffs, 3)
        derivatives["velocity"].append(float(np.polyval(first, 0.0)))
        derivatives["acceleration"].append(float(np.polyval(second, 0.0)))
        derivatives["jerk"].append(
            float(np.polyval(third, 0.0)) if len(third) else 0.0)

    result = []
    for key in ("velocity", "acceleration", "jerk"):
        value = explicit[key]
        if isinstance(value, (list, tuple)):
            result.append(np.asarray(value, dtype=np.float64))
        else:
            result.append(np.asarray(derivatives[key], dtype=np.float64))
    return tuple(result)


def _goal_at(events: Sequence[Dict[str, Any]], time_s: float) -> np.ndarray:
    goals = sorted(
        [event for event in events if event.get("event") == "goal"],
        key=lambda event: int(event.get("stamp_ns", 0)),
    )
    if not goals:
        raise BuildError("missing_goal")
    effective = None
    for event in goals:
        if int(event.get("stamp_ns", 0)) / 1e9 > time_s + 1e-9:
            break
        effective = event.get("details") or {}
    if effective is None:
        effective = goals[0].get("details") or {}
    if effective.get("waypoints"):
        position = effective["waypoints"][-1]
    else:
        position = effective.get("position")
    if position is None:
        raise BuildError("missing_goal")
    array = np.asarray(position, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise BuildError("invalid_goal")
    return array


def _nearest(indices: np.ndarray, times: np.ndarray,
             target: float) -> Optional[int]:
    dists = np.abs(times[indices] - target)
    if not len(dists):
        return None
    best = float(np.min(dists))
    if best > MAX_DEPTH_ERROR_S + 1e-12:
        return None
    tied = indices[np.isclose(dists, best, atol=1e-9, rtol=0.0)]
    order = np.lexsort((tied, times[tied]))
    return int(tied[order[0]])


def _split_for(scene: str, frozen: Dict[str, str],
               config: Dict[str, Any]) -> str:
    if scene in frozen:
        return frozen[scene]
    seed = int(config.get("split_seed", 0))
    ratio = int(hashlib.sha256(
        ("%d:%s" % (seed, scene)).encode("utf-8")).hexdigest()[:8], 16)
    value = ratio / 0xFFFFFFFF
    if value < SPLIT_RATIOS[0]:
        split = "train"
    elif value < SPLIT_RATIOS[1]:
        split = "validation"
    else:
        split = "test"
    frozen[scene] = split
    return split


def _clip_id(recording: Dict[str, Any]) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", recording["recording_id"])
    return "clip_%s" % safe


def _build_state_goal(candidates: Sequence[Dict[str, Any]], selected: Sequence[int],
                      events: Sequence[Dict[str, Any]], anchor: float,
                      segment_indices: np.ndarray) -> np.ndarray:
    position, quat = _frame_pose(candidates[selected[0]]["frame"])
    velocity, acceleration, jerk = _motion(
        candidates, selected[0], segment_indices)
    rotation = _quat_to_rot(quat)
    goal = _goal_at(events, anchor)
    body_rotation = rotation.T
    goal_body = body_rotation @ (goal - position)
    state_goal = np.concatenate([
        np.zeros(3),
        body_rotation @ velocity,
        body_rotation @ acceleration,
        body_rotation @ jerk,
        quat,
        goal_body,
        np.zeros(3),
        np.zeros(3),
    ]).astype(np.float32)
    if state_goal.shape != (STATE_GOAL_DIM,) or not np.all(
            np.isfinite(state_goal)):
        raise BuildError("invalid_state_goal")
    return state_goal


def _relative_events(events: Sequence[Dict[str, Any]],
                     origin_ns: int) -> List[Dict[str, Any]]:
    converted = []
    for event in events:
        copy = dict(event)
        details = copy.get("details")
        if isinstance(details, dict):
            copy["details"] = dict(details)
        stamp = copy.get("stamp_ns")
        if isinstance(stamp, int):
            copy["time_s"] = (stamp - origin_ns) / 1e9
        details = copy.get("details")
        if copy.get("event") == "plan" and isinstance(details, dict):
            start = details.get("start_WT_pos")
            if isinstance(start, dict):
                start_ns = int(start.get("sec", 0)) * 10 ** 9 \
                    + int(start.get("nsec", 0))
                copy["start_time_s"] = (start_ns - origin_ns) / 1e9
            elif "start_time_s" not in copy:
                copy["start_time_s"] = copy.get("time_s", 0.0)
        converted.append(copy)
    return converted


def _phase2_row(candidates: Sequence[Dict[str, Any]],
                selected: Sequence[int],
                segment_indices: np.ndarray,
                recording: Dict[str, Any],
                anchor: float,
                previous_anchor: Optional[float],
                v_cmd: float,
                limits: Dict[str, Any]) -> Dict[str, Any]:
    position, quat = _frame_pose(candidates[selected[0]]["frame"])
    velocity, acceleration, _ = _motion(
        candidates, selected[0], segment_indices)
    rotation = _quat_to_rot(quat)
    body_rotation = rotation.T
    init_pva = np.concatenate([
        np.zeros(3),
        body_rotation @ velocity,
        body_rotation @ acceleration,
    ])
    times_rel = []
    pvaj_body = []
    window = sorted({
        int(item) for item in segment_indices
        if anchor - 1e-9 <= candidates[int(item)]["time"]
        <= anchor + ACTION_HORIZON_S + 1e-9
    } | {int(selected[0])})
    for item in window:
        frame_position, _ = _frame_pose(candidates[item]["frame"])
        frame_velocity, frame_acceleration, frame_jerk = _motion(
            candidates, item, segment_indices)
        times_rel.append(candidates[item]["time"] - anchor)
        pvaj_body.append(np.concatenate([
            body_rotation @ (frame_position - position),
            body_rotation @ frame_velocity,
            body_rotation @ frame_acceleration,
            body_rotation @ frame_jerk,
        ]))
    fitted = fit_action(
        np.asarray(times_rel, dtype=np.float64),
        np.asarray(pvaj_body, dtype=np.float64),
        init_pva, limits)
    if not fitted["valid"]:
        raise BuildError(fitted.get("reason") or "phase2_fit_invalid")

    errors = fitted.get("errors") or {}
    fit_errors = {}
    for key in ("position_max", "velocity_max", "acceleration_max"):
        raw = errors.get(key)
        if isinstance(raw, bool) or not isinstance(
                raw, (int, float, np.floating)):
            raise BuildError("invalid_fit_errors", key)
        value = float(raw)
        if not np.isfinite(value) or value < 0.0:
            raise BuildError("invalid_fit_errors", key)
        fit_errors[key] = value

    origin_ns = int(round(candidates[0]["time"] * 1e9))
    events = _relative_events(recording["events"], origin_ns)
    previous = previous_condition(
        events, previous_anchor,
        {"position": position, "orientation_wxyz": quat},
        limits)
    return {
        "v_cmd": v_cmd,
        "action_free": fitted["free"],
        "prev_ctrl": previous["ctrl"],
        "prev_available": previous["available"],
        "fit_errors": fit_errors,
    }



def _with_output_intrinsics(camera: Any) -> Any:
    if not isinstance(camera, dict):
        return camera
    source = camera.get("color") or camera.get("depth")
    if not isinstance(source, dict) or "K" not in source:
        return camera
    width = source.get("width")
    height = source.get("height")
    intrinsics = source.get("K")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        return camera
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        return camera
    if not isinstance(intrinsics, list) or len(intrinsics) != 9:
        return camera
    values = []
    for value in intrinsics:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return camera
        value = float(value)
        if not np.isfinite(value):
            return camera
        values.append(value)
    fx, skew, cx, zero, fy, cy, zero2, zero3, last = values
    if fx <= 0.0 or fy <= 0.0 or last != 1.0:
        return camera
    if any(value != 0.0 for value in (skew, zero, zero2, zero3)):
        return camera

    x0, y0, crop_w, crop_h = crop_box(width, height)
    scale_x = DEPTH_WIDTH / float(crop_w)
    scale_y = DEPTH_HEIGHT / float(crop_h)
    result = dict(camera)
    result["crop"] = {
        "x": int(x0), "y": int(y0),
        "width": int(crop_w), "height": int(crop_h),
    }
    result["resize"] = {
        "source_width": int(width),
        "source_height": int(height),
        "output_width": DEPTH_WIDTH,
        "output_height": DEPTH_HEIGHT,
    }
    result["output_K"] = [
        fx * scale_x, 0.0, (cx - x0) * scale_x,
        0.0, fy * scale_y, (cy - y0) * scale_y,
        0.0, 0.0, 1.0,
    ]
    return result


def _build_clip(recording: Dict[str, Any], export_root: Path,
                frozen: Dict[str, str], config: Dict[str, Any],
                phase2_enabled: bool, v_cmd: Optional[float],
                limits: Dict[str, Any]) -> Tuple[Dict[str, Any], int, Dict[str, int]]:
    rejected: Dict[str, int] = {}

    def bump(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    frames = [
        frame for frame in recording["frames"]
        if frame.get("valid", True) and frame.get("depth")
    ]
    frames.sort(key=lambda frame: _frame_depth_ns(frame))
    candidates: List[Dict[str, Any]] = []
    for frame in frames:
        path = recording["directory"] / frame["depth"]
        if not path.is_file():
            bump("depth_missing")
            continue
        try:
            depth01, invalid_fraction = _load_depth(path)
        except BuildError:
            bump("depth_load_failed")
            continue
        candidates.append({
            "frame": frame,
            "time": _frame_depth_ns(frame) / 1e9,
            "depth": depth01,
            "invalid_fraction": invalid_fraction,
        })
    if not candidates:
        raise BuildError("no_depth_frames")

    recording_v_cmd = recording["metadata"].get("v_cmd_mps")
    try:
        recording_v_cmd = (
            None if recording_v_cmd is None else float(recording_v_cmd))
    except (TypeError, ValueError):
        recording_v_cmd = None
    phase2_for_recording = bool(
        phase2_enabled and v_cmd is not None and recording_v_cmd is not None
        and abs(recording_v_cmd - float(v_cmd)) <= 1e-9
        and recording["manifest"].get("legacy") is not True)
    if phase2_enabled and not phase2_for_recording:
        bump("phase2_v_cmd_mismatch")

    legacy_allowed = (
        recording["manifest"].get("legacy") is True
        and config.get("allow_legacy_assumed", False) is True)

    times = np.asarray([item["time"] for item in candidates], dtype=np.float64)
    depth_array = np.stack([item["depth"] for item in candidates]).astype(
        np.float32)

    cuts = []
    gaps = np.diff(times)
    median_gap = float(np.median(gaps)) if len(gaps) else 0.0
    if median_gap > 0.0:
        for index, gap in enumerate(gaps):
            if gap > SEGMENT_GAP_FACTOR * median_gap:
                cuts.append(float(times[index + 1]))
    for event in recording["events"]:
        name = str(event.get("event", ""))
        if name == "goal" or name in ("frame_dropped", "queue_full") \
                or "fail" in name or "stop" in name:
            stamp = event.get("stamp_ns")
            if isinstance(stamp, int) and times[0] < stamp / 1e9 < times[-1]:
                cuts.append(stamp / 1e9)
    cuts = sorted(set(cuts))
    if cuts:
        segment_ids = np.searchsorted(
            np.asarray(cuts, dtype=np.float64), times, side="right")
    else:
        segment_ids = np.zeros(len(times), dtype=np.int64)

    sample_ids: List[str] = []
    frame_indices: List[np.ndarray] = []
    sample_times: List[np.ndarray] = []
    state_goals: List[np.ndarray] = []
    phase2_indices: List[int] = []
    phase2_v_cmd: List[float] = []
    phase2_action_free: List[np.ndarray] = []
    phase2_prev_ctrl: List[np.ndarray] = []
    phase2_prev_available: List[bool] = []
    phase2_fit_position: List[float] = []
    phase2_fit_velocity: List[float] = []
    phase2_fit_acceleration: List[float] = []
    first_time = float(times[0])

    for segment in np.unique(segment_ids):
        indices = np.where(segment_ids == segment)[0]
        if not len(indices):
            continue
        segment_times = times[indices]
        anchor = float(segment_times[0])
        previous_anchor = None
        while True:
            if anchor + ACTION_HORIZON_S > segment_times[-1] + MAX_DEPTH_ERROR_S:
                bump("missing_future")
                break
            selected = []
            aligned = True
            for offset in WINDOW_OFFSETS_S:
                chosen = _nearest(indices, times, anchor + offset)
                if chosen is None:
                    aligned = False
                    break
                selected.append(chosen)
            if not aligned:
                bump("alignment")
                anchor += ANCHOR_PERIOD_S
                continue
            if len(set(selected)) != WINDOW_FRAMES or not np.all(
                    np.diff(selected) > 0):
                bump("duplicate_frames")
                anchor += ANCHOR_PERIOD_S
                continue
            if not all(_sync_ok(candidates[item]["frame"])
                       for item in selected):
                bump("state_sync")
                anchor += ANCHOR_PERIOD_S
                continue
            if not all(
                    render_pose_ok(candidates[item]["frame"])
                    or (legacy_allowed and candidates[item]["frame"].get(
                        "render_pose_verified_source") == "legacy_assumed")
                    for item in selected):
                bump("unverified_render_pose")
                anchor += ANCHOR_PERIOD_S
                continue
            if any(candidates[item]["invalid_fraction"] > MAX_INVALID_FRACTION
                   for item in selected):
                bump("invalid_depth")
                anchor += ANCHOR_PERIOD_S
                continue
            try:
                state_goal = _build_state_goal(
                    candidates, selected, recording["events"], anchor, indices)
            except BuildError as exc:
                bump(exc.reason)
                anchor += ANCHOR_PERIOD_S
                continue

            sample_ids.append("%s_%05d" % (
                _clip_id(recording), len(sample_ids)))
            frame_indices.append(np.asarray(selected, dtype=np.int64))
            sample_times.append(
                np.asarray([times[item] - first_time for item in selected],
                           dtype=np.float64))
            state_goals.append(state_goal)
            sample_index = len(sample_ids) - 1
            if phase2_for_recording and v_cmd is not None:
                verified = all(
                    render_pose_ok(candidates[item]["frame"])
                    for item in selected)
                if not verified:
                    bump("phase2_unverified_render_pose")
                else:
                    try:
                        row = _phase2_row(
                            candidates, selected, indices, recording,
                            anchor, previous_anchor, v_cmd, limits)
                    except BuildError as exc:
                        bump("phase2_%s" % exc.reason)
                    else:
                        phase2_indices.append(sample_index)
                        phase2_v_cmd.append(v_cmd)
                        phase2_action_free.append(row["action_free"])
                        phase2_prev_ctrl.append(row["prev_ctrl"])
                        phase2_prev_available.append(row["prev_available"])
                        phase2_fit_position.append(
                            row["fit_errors"]["position_max"])
                        phase2_fit_velocity.append(
                            row["fit_errors"]["velocity_max"])
                        phase2_fit_acceleration.append(
                            row["fit_errors"]["acceleration_max"])
            previous_anchor = anchor - first_time
            anchor += ANCHOR_PERIOD_S

    clip_id = _clip_id(recording)
    clip_dir = export_root / "clips" / clip_id
    clip_dir.mkdir(parents=True)
    depth_rel = "clips/%s/depth.npy" % clip_id
    samples_rel = "clips/%s/samples.npz" % clip_id
    np.save(export_root / depth_rel, depth_array)
    np.savez(
        export_root / samples_rel,
        sample_ids=np.asarray(sample_ids, dtype="U64"),
        frame_indices=(
            np.stack(frame_indices).astype(np.int64) if frame_indices
            else np.zeros((0, WINDOW_FRAMES), dtype=np.int64)),
        timestamps=(
            np.stack(sample_times).astype(np.float64) if sample_times
            else np.zeros((0, WINDOW_FRAMES), dtype=np.float64)),
        state_goal=(
            np.stack(state_goals).astype(np.float32) if state_goals
            else np.zeros((0, STATE_GOAL_DIM), dtype=np.float32)),
    )

    scene = str(
        (recording["metadata"].get("record_identity") or {}).get("scene")
        or recording["metadata"].get("scene")
        or recording["directory"].name)
    split = _split_for(scene, frozen, config)
    camera = _with_output_intrinsics((
        (recording.get("status") or {}).get("camera")
        or recording["metadata"].get("camera")
        or {"source": "unconfigured"}
    ))
    phase2_rel = None
    if phase2_indices:
        phase2_rel = "clips/%s/phase2_samples.npz" % clip_id
        np.savez(
            export_root / phase2_rel,
            sample_indices=np.asarray(phase2_indices, dtype=np.int64),
            v_cmd=np.asarray(phase2_v_cmd, dtype=np.float32),
            action_free=np.stack(phase2_action_free).astype(np.float32),
            prev_ctrl=np.stack(phase2_prev_ctrl).astype(np.float32),
            prev_available=np.asarray(
                phase2_prev_available, dtype=np.bool_),
            fit_position_error=np.asarray(
                phase2_fit_position, dtype=np.float32),
            fit_velocity_error=np.asarray(
                phase2_fit_velocity, dtype=np.float32),
            fit_acceleration_error=np.asarray(
                phase2_fit_acceleration, dtype=np.float32),
        )
    entry = {
        "clip_id": clip_id,
        "depth": depth_rel,
        "samples": samples_rel,
        "F": int(depth_array.shape[0]),
        "S": len(sample_ids),
        "K": len(phase2_indices),
        "source_recording_id": recording["recording_id"],
        "scene_id": scene,
        "split": split,
        "camera": camera,
        "quality": {
            "render_pose_verified_source": (
                "legacy_assumed"
                if recording["manifest"].get("legacy") is True
                else "recorded_frame_flags"),
            "phase1_pose_policy": (
                "legacy_assumed_allowed"
                if legacy_allowed else "verified_required"),
            "allow_legacy_assumed": config.get("allow_legacy_assumed", False),
        },
        "files": {
            depth_rel: _sha256_file(export_root / depth_rel),
            samples_rel: _sha256_file(export_root / samples_rel),
        },
    }
    if phase2_rel is not None:
        entry["phase2_samples"] = phase2_rel
        entry["files"][phase2_rel] = _sha256_file(export_root / phase2_rel)
    return entry, len(sample_ids), rejected


def _export_digest(recordings: Sequence[Dict[str, Any]],
                   config: Dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(SCHEMA_VERSION.encode("utf-8"))
    digest.update(json.dumps(config, sort_keys=True, default=str).encode("utf-8"))
    digest.update(json.dumps(
        preprocessing_metadata(config), sort_keys=True,
        default=str).encode("utf-8"))
    for recording in recordings:
        digest.update(recording["recording_id"].encode("utf-8"))
        for path in sorted(recording["directory"].rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(recording["directory"]).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(_sha256_file(path).encode("utf-8"))
    return "exp_%s" % digest.hexdigest()[:16]


def _load_splits(output: Path) -> Dict[str, str]:
    path = output / "splits.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): str(value) for key, value in payload.items()}


def _write_splits(output: Path, frozen: Dict[str, str]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "splits.json"
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8")
    os.replace(temp, path)


def _dataset_manifest(clips: Sequence[Dict[str, Any]],
                      config: Dict[str, Any]) -> Dict[str, Any]:
    model = dict(MODEL_CONTRACT)
    model["window_offsets_s"] = list(WINDOW_OFFSETS_S)
    phase2 = any(int(clip.get("K", 0)) > 0 for clip in clips)
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": PROFILE,
        "model": model,
        "preprocessing": preprocessing_metadata(config),
        "conventions": {
            "depth": "clip(depth_m/20,0,1)",
            "state_frame": "body",
            "quat_order": "wxyz",
            "goal": "task_goal",
        },
        "phases": {"1": True, "2": phase2},
        "clips": list(clips),
    }


def _result(export_id: str, directory: Path, recordings: int,
            clips: int, samples: int, rejected: Dict[str, int],
            phase2_samples: int = 0, phase2_unavailable: bool = False,
            reused: bool = False) -> Dict[str, Any]:
    return {
        "export_id": export_id,
        "output_dir": str(directory),
        "recordings": recordings,
        "clips": clips,
        "phase1_samples": samples,
        "phase2_samples": phase2_samples,
        "phase2_unavailable": phase2_unavailable,
        "rejected": dict(rejected),
        "published": True,
        "reused": reused,
    }


def build_dataset(source: Path, output: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    """Build a Phase 1 training package from closed raw recordings."""
    source = Path(source)
    output = Path(output)
    config = dict(config or {})
    _validate_config(config)
    recordings, rejected = _discover(source)
    if not recordings:
        return {
            "export_id": None,
            "output_dir": None,
            "recordings": 0,
            "clips": 0,
            "phase1_samples": 0,
            "phase2_samples": 0,
            "rejected": rejected,
            "published": False,
            "status": "no_closed_recordings",
        }

    export_id = _export_digest(recordings, config)
    final_dir = output / export_id
    phases = config.get("phases", [1])
    phase2_requested = 2 in phases
    raw_v_cmd = config.get("v_cmd_mps")
    v_cmd = None if raw_v_cmd is None else float(raw_v_cmd)
    phase2_enabled = bool(
        phase2_requested and v_cmd is not None and v_cmd > 0.0)
    if phase2_requested and not phase2_enabled:
        rejected["phase2_missing_command"] = rejected.get(
            "phase2_missing_command", 0) + 1
    limits = config.get("phase2_limits") or {}

    if final_dir.is_dir():
        try:
            manifest = validate_dataset(final_dir)
            if manifest.get("preprocessing") != preprocessing_metadata(config):
                raise BuildError(
                    "export_exists_invalid",
                    "preprocessing metadata mismatch: %s" % final_dir)
            total_phase2 = sum(clip["K"] for clip in manifest["clips"])
            return _result(
                export_id, final_dir, len(recordings),
                len(manifest["clips"]),
                sum(clip["S"] for clip in manifest["clips"]),
                rejected,
                phase2_samples=total_phase2,
                phase2_unavailable=bool(
                    phase2_requested and total_phase2 == 0),
                reused=True)
        except ContractError:
            raise BuildError(
                "export_exists_invalid",
                "existing export is invalid: %s" % final_dir)

    frozen = _load_splits(output)
    frozen.update({
        str(scene): str(split)
        for scene, split in (config.get("splits") or {}).items()
    })

    temp_dir = output / (export_id + ".tmp")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    clips = []
    total_samples = 0
    total_phase2 = 0
    try:
        for recording in recordings:
            try:
                entry, samples, clip_rejected = _build_clip(
                    recording, temp_dir, frozen, config,
                    phase2_enabled, v_cmd, limits)
            except BuildError as exc:
                rejected[exc.reason] = rejected.get(exc.reason, 0) + 1
                continue
            for reason, count in clip_rejected.items():
                rejected[reason] = rejected.get(reason, 0) + count
            clips.append(entry)
            total_samples += samples
            total_phase2 += int(entry["K"])

        if not clips:
            shutil.rmtree(temp_dir)
            return {
                "export_id": export_id,
                "output_dir": None,
                "recordings": len(recordings),
                "clips": 0,
                "phase1_samples": 0,
                "phase2_samples": 0,
                "phase2_unavailable": bool(phase2_requested),
                "rejected": rejected,
                "published": False,
                "status": "no_clips",
            }

        if total_samples == 0:
            shutil.rmtree(temp_dir)
            return {
                "export_id": export_id,
                "output_dir": None,
                "recordings": len(recordings),
                "clips": len(clips),
                "phase1_samples": 0,
                "phase2_samples": 0,
                "phase2_unavailable": bool(phase2_requested),
                "rejected": rejected,
                "published": False,
                "status": "no_samples",
            }

        manifest = _dataset_manifest(clips, config)
        (temp_dir / "dataset.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8")
        validate_dataset(temp_dir)
        output.mkdir(parents=True, exist_ok=True)
        os.replace(temp_dir, final_dir)
        _write_splits(output, frozen)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise

    return _result(
        export_id, final_dir, len(recordings), len(clips),
        total_samples, rejected,
        phase2_samples=total_phase2,
        phase2_unavailable=bool(phase2_requested and total_phase2 == 0))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build a WAM training package")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config-json", default="{}")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config_json)
    except ValueError as exc:
        print(json.dumps({
            "raw_collection_status": "unknown",
            "export_status": "failed",
            "phase1_samples": 0,
            "phase2_samples": 0,
            "reasons": {"invalid_config": str(exc)},
        }, ensure_ascii=False, sort_keys=True))
        return 2
    if not isinstance(config, dict):
        config = {}
    try:
        result = build_dataset(Path(args.source), Path(args.output), config)
    except BuildError as exc:
        print(json.dumps({
            "raw_collection_status": "ok",
            "export_status": "failed",
            "phase1_samples": 0,
            "phase2_samples": 0,
            "reasons": {exc.reason: 1},
            "error": str(exc),
        }, ensure_ascii=False, sort_keys=True))
        return 21
    except Exception as exc:
        print(json.dumps({
            "raw_collection_status": "ok",
            "export_status": "failed",
            "phase1_samples": 0,
            "phase2_samples": 0,
            "reasons": {"unexpected_error": type(exc).__name__},
            "error": str(exc),
        }, ensure_ascii=False, sort_keys=True))
        return 21

    result["raw_collection_status"] = "ok"
    result["reasons"] = result.get("rejected", {})
    if not result.get("published"):
        result["export_status"] = "failed"
    elif result.get("phase2_unavailable"):
        result["export_status"] = "phase2_unavailable"
    else:
        result["export_status"] = "ok"
    print(json.dumps(
        result, ensure_ascii=False, sort_keys=True, default=str))
    if not result.get("published"):
        return 21
    if result.get("phase2_unavailable"):
        return 20
    return 0


if __name__ == "__main__":
    sys.exit(main())
