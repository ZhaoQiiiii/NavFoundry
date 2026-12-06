"""Continuous phase-1 clips and nine-frame camera-proxy State-Goal samples.

A clip is one contiguous run inside a single analysis window / coordinate
domain. Splits come from hard boundaries, missing source frames, model failure
runs and anomalous time gaps measured against the domain's own median delta.
Windows never borrow history or future frames across a clip boundary.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from drone_pipeline.tasks.conversion.dataset_export.managed_bundle_contract import (
    build_clip_identity,
)

DEFAULT_POLICY = {
    "frame_offsets_seconds": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
    "pts_tolerance_seconds": 0.04,
    "history_seconds": 0.5,
    "history_min_points": 4,
    "max_gap_factor": 1.5,
}


def select_frame_indices(times, targets):
    """Nearest frame per target; equal distance selects the earlier frame."""
    times = np.asarray(times, dtype=float)
    targets = np.asarray(targets, dtype=float)
    right = np.searchsorted(times, targets).clip(0, len(times) - 1)
    left = (right - 1).clip(0)
    left_distance = np.abs(times[left] - targets)
    right_distance = np.abs(times[right] - targets)
    tied = np.isclose(left_distance, right_distance, rtol=0.0, atol=1e-12)
    return np.where((left_distance < right_distance) | tied, left, right)


def _shots(prediction):
    if isinstance(prediction, dict) and isinstance(prediction.get("shots"), list):
        return prediction["shots"]
    return [prediction]


def _hard_boundary_frames(sample):
    frames = []
    for item in (sample.get("quality") or {}).get("hard_boundaries") or []:
        frame = item.get("frame") if isinstance(item, dict) else item
        if type(frame) is int:
            frames.append(frame)
    return frames


def _failure_ranges(shot):
    ranges = []
    for item in shot.get("failure_ranges") or []:
        if isinstance(item, dict):
            start = item.get("start_frame", item.get("start"))
            end = item.get("end_frame_exclusive", item.get("end"))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start, end = item
        else:
            continue
        if type(start) is int and type(end) is int and end > start:
            ranges.append((start, end))
    return ranges


def _split_shot(sample, window, shot, policy):
    times = np.asarray(shot.get("timestamps"), dtype=float)
    poses = np.asarray(shot.get("camera_to_world"), dtype=float)
    indices = np.asarray(shot.get("source_frame_indices"))
    count = len(times)
    if (not count or poses.shape != (count, 4, 4) or indices.shape != (count,)
            or indices.dtype.kind not in "iu" or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or np.any(np.diff(indices) <= 0)):
        raise ValueError("invalid_prediction_timeline")
    window_id = window.get("window_id") or window.get("analysis_window_id")
    if not isinstance(window_id, str) or not window_id:
        return []
    domain = (shot.get("coordinate_domain") or shot.get("coordinate_frame_id")
              or window.get("coordinate_domain"))
    if not isinstance(domain, str) or not domain:
        return []
    good = np.isfinite(poses).all(axis=(1, 2))
    cuts = {}

    position = 0
    while position < count:
        if good[position]:
            position += 1
            continue
        end = position
        while end < count and not good[end]:
            end += 1
        cuts.setdefault(position, "model_failure")
        cuts.setdefault(end, "model_failure")
        position = end

    for position in range(1, count):
        delta = int(indices[position] - indices[position - 1])
        if delta != 1:
            cuts.setdefault(position, "missing_source_frame" if delta > 1
                            else "source_frame_break")

    factor = float(policy.get("max_gap_factor", DEFAULT_POLICY["max_gap_factor"]))
    if factor <= 0:
        raise ValueError("invalid_max_gap_factor")
    deltas = np.diff(times)
    positive = deltas[deltas > 0]
    threshold = None
    if len(positive):
        threshold = float(np.median(positive)) * factor
        for position in range(1, count):
            if deltas[position - 1] > threshold:
                cuts.setdefault(position, "time_gap")

    for frame in _hard_boundary_frames(sample):
        position = int(np.searchsorted(indices, frame, side="left"))
        if 0 < position < count:
            cuts.setdefault(position, "hard_boundary")

    for start_frame, end_frame in _failure_ranges(shot):
        start_position = int(np.searchsorted(indices, start_frame, side="left"))
        end_position = int(np.searchsorted(indices, end_frame, side="left"))
        if 0 < start_position < count:
            cuts.setdefault(start_position, "model_failure")
        if 0 < end_position < count:
            cuts.setdefault(end_position, "model_failure")

    boundaries = [0] + sorted(cuts) + [count]
    clips = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start or not good[start:end].all():
            continue
        run = indices[start:end]
        if np.any(np.diff(run) != 1):
            continue
        source_start = int(run[0])
        source_end = int(run[-1]) + 1
        if source_end - source_start != end - start:
            continue
        identity = build_clip_identity(
            sample.get("source") or {},
            {"start_frame": source_start, "end_frame_exclusive": source_end,
             "analysis_window_id": window_id, "coordinate_domain": domain},
            policy)
        clip = dict(identity, sample_id=sample.get("sample_id"),
                    analysis_window_id=window_id,
                    coordinate_frame_id=shot.get("coordinate_frame_id"),
                    shot_start=window.get("shot_start"),
                    scale_status=shot.get("scale_status", "unknown"),
                    row_range=[start, end],
                    source_frame_range=[source_start, source_end],
                    timestamps=times[start:end].copy(),
                    camera_to_world=poses[start:end].copy(),
                    source_frame_indices=run.copy(),
                    frame_valid=good[start:end].copy(),
                    time_gap_threshold_seconds=threshold,
                    start_reason=(window.get("start_reason") if start == 0
                                  else cuts.get(start, "internal_split")),
                    end_reason=(window.get("end_reason") if end == count
                                else cuts.get(end, "internal_split")))
        intrinsics = shot.get("intrinsics")
        if intrinsics is not None:
            intrinsics = np.asarray(intrinsics)
            if intrinsics.shape[:1] == (count,):
                clip["intrinsics"] = intrinsics[start:end].copy()
        clips.append(clip)
    return clips


def split_phase1_clips(sample, prediction, policy):
    """Split every analysis window into contiguous exportable clips."""
    available = {}
    for shot in _shots(prediction):
        if not isinstance(shot, dict) or shot.get("execution", "succeeded") != "succeeded":
            continue
        window_id = shot.get("analysis_window_id") or shot.get("window_id")
        if isinstance(window_id, str):
            available.setdefault(window_id, shot)
    clips = []
    for window in (sample.get("analysis") or {}).get("windows") or []:
        window_id = window.get("window_id") or window.get("analysis_window_id")
        shot = available.get(window_id)
        if shot is None:
            shot = next((candidate for candidate in available.values()
                         if candidate.get("start_frame") == window.get("start_frame")
                         and candidate.get("end_frame_exclusive")
                         == window.get("end_frame_exclusive")), None)
        if shot is not None:
            clips.extend(_split_shot(sample, window, shot, policy or {}))
    return clips


def build_phase1_samples(record, frame_valid, policy):
    """Build the nine-frame windows and 25-d State-Goal for one clip."""
    settings = dict(DEFAULT_POLICY)
    settings.update(policy or {})
    times = np.asarray(record.get("timestamps"), dtype=float)
    poses = np.asarray(record.get("camera_to_world"), dtype=float)
    offsets = np.asarray(settings["frame_offsets_seconds"], dtype=float)
    history_seconds = float(settings["history_seconds"])
    tolerance = float(settings["pts_tolerance_seconds"])
    history_min = int(settings["history_min_points"])
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or poses.shape != (len(times), 4, 4)
            or history_seconds <= 0 or tolerance <= 0 or history_min < 4
            or offsets.shape != (9,) or offsets[0] != 0 or np.any(np.diff(offsets) <= 0)):
        raise ValueError("invalid_state_inputs")
    valid = np.asarray(frame_valid)
    if valid.shape != (len(times),):
        raise ValueError("invalid_frame_valid_shape")
    good = np.isfinite(poses).all(axis=(1, 2)) & valid.astype(bool)
    rows, states, rejections = [], [], []
    for start in range(len(times)):
        now = times[start]
        if now - times[0] < history_seconds:
            rejections.append({"start_row": start, "reason": "insufficient_history"})
            continue
        targets = now + offsets
        indices = select_frame_indices(times, targets)
        if len(np.unique(indices)) != 9:
            rejections.append({"start_row": start, "reason": "missing_future_frame"})
            continue
        if np.any(np.abs(times[indices] - targets) > tolerance):
            rejections.append({"start_row": start, "reason": "missing_future_frame"})
            continue
        history = np.flatnonzero((times >= now - history_seconds) & (times <= now))
        if len(history) < history_min:
            rejections.append({"start_row": start, "reason": "insufficient_history"})
            continue
        if not good[history[0]:indices[-1] + 1].all():
            rejections.append({"start_row": start, "reason": "invalid_referenced_frame"})
            continue
        coefficients = np.polynomial.polynomial.polyfit(
            times[history] - now, poses[history, :3, 3], 3)
        rotation = poses[start, :3, :3]
        derivatives = [rotation.T @ (coefficients[order] * math.factorial(order))
                       for order in (1, 2, 3)]
        quaternion = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
        if quaternion[0] < 0:
            quaternion = -quaternion
        goal = rotation.T @ (poses[indices[-1], :3, 3] - poses[start, :3, 3])
        state = np.concatenate([np.zeros(3), *derivatives, quaternion, goal,
                                np.zeros(6)])
        if not np.isfinite(state).all():
            rejections.append({"start_row": start, "reason": "nonfinite_state"})
            continue
        rows.append(indices)
        states.append(state)
    frame_indices = np.asarray(rows, dtype=np.int64).reshape(-1, 9)
    state_goal = np.asarray(states, dtype=np.float32).reshape(-1, 25)
    by_reason = {}
    for row in rejections:
        by_reason[row["reason"]] = by_reason.get(row["reason"], 0) + 1
    return {
        "frame_indices": frame_indices,
        "timestamps": times[frame_indices],
        "state_goal": state_goal,
        "counts": {"candidates": len(times), "kept": len(frame_indices),
                   "rejected": len(rejections), "rejected_by_reason": by_reason},
        "rejections": rejections,
    }
