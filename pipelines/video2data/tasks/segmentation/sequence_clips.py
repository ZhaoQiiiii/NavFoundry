"""Continuous sequence clips: one contiguous run per analysis window/domain.

Splits come from hard boundaries, missing source frames, model failure runs
and anomalous time gaps measured against the domain's own median delta.
Training windows are generated later by the downstream training pipeline;
this module only splits.
"""
import numpy as np

from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    build_sequence_identity,
)

DEFAULT_MAX_GAP_FACTOR = 1.5


def prediction_shots(prediction):
    if isinstance(prediction, dict) and isinstance(prediction.get("shots"), list):
        return prediction["shots"]
    return [prediction]


def hard_boundary_frames(sample):
    frames = []
    for item in (sample.get("quality") or {}).get("hard_boundaries") or []:
        frame = item.get("frame") if isinstance(item, dict) else item
        if type(frame) is int:
            frames.append(frame)
    return frames


def failure_ranges(shot):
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


def split_shot(sample, window, shot, policy):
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

    factor = float(policy.get("max_gap_factor", DEFAULT_MAX_GAP_FACTOR))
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

    for frame in hard_boundary_frames(sample):
        position = int(np.searchsorted(indices, frame, side="left"))
        if 0 < position < count:
            cuts.setdefault(position, "hard_boundary")

    for start_frame, end_frame in failure_ranges(shot):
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
        source_sha256 = (sample.get("source") or {}).get("sha256")
        identity = build_sequence_identity(
            source_sha256, [source_start, source_end], window_id, domain)
        clip = dict(identity, video_id=source_sha256,
                    analysis_window_id=window_id,
                    coordinate_domain=domain,
                    scale_status=shot.get("scale_status", "unknown"),
                    row_range=[start, end],
                    source_frame_range=[source_start, source_end],
                    shot_start=window.get("shot_start"),
                    timestamps=times[start:end].copy(),
                    camera_to_world=poses[start:end].copy(),
                    source_frame_indices=run.copy(),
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


def split_sequence_clips(sample, prediction, policy):
    """Split every analysis window into contiguous exportable sequences."""
    available = {}
    for shot in prediction_shots(prediction):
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
            clips.extend(split_shot(sample, window, shot, policy or {}))
    return clips
