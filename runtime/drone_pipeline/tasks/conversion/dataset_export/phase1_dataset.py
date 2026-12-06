"""Training export and independent reader for the phase-1 dataset.

Layout: ``<staging>/training/clips/video_<sha>/clip_<id>/`` with depth.npy,
samples.npz, trajectory.npz and optional color.npy. The training manifest alone
owns this inventory; reports and review resources are never required to read a
batch. Storage gives up float64 trajectory precision after fitting, never before.
"""
import math
from pathlib import Path

import cv2
import numpy as np

from common.storage.local import (
    atomic_json,
    digest,
    inventory,
    read_json,
    safe_child,
    sha256,
)
from drone_pipeline.tasks.conversion.dataset_export.managed_bundle_contract import (
    TRAINING_SCHEMA_VERSION,
    build_source_rows,
    validate_training_manifest,
)
from drone_pipeline.tasks.segmentation.phase1_windows import build_phase1_samples
from drone_pipeline.tasks.segmentation.wam_windows import assign_source_splits

TRAINING_DIRECTORY = "training"
DEPTH_SIZE = (160, 96)
DEPTH_NORMALIZATION_METERS = 20.0


def _source_rows(sources):
    if all(isinstance(row, dict) and "video_id" in row and "aliases" in row
           for row in sources):
        rows = [dict(row) for row in sources]
    else:
        rows = build_source_rows(sources)
    seen = set()
    for row in rows:
        if row["video_id"] in seen:
            raise ValueError("duplicate_source_video")
        seen.add(row["video_id"])
    return rows


def _training_relative(relative_path):
    value = str(relative_path)
    prefix = TRAINING_DIRECTORY + "/"
    if value.startswith(prefix):
        value = value[len(prefix):]
    if not value.startswith("clips/"):
        raise ValueError("invalid_clip_relative_path")
    return value


def _resize_depth(depth, valid):
    resized = np.stack([cv2.resize(frame, DEPTH_SIZE, interpolation=cv2.INTER_NEAREST)
                        for frame in depth])
    resized_valid = np.stack([cv2.resize(frame.astype(np.uint8), DEPTH_SIZE,
                                         interpolation=cv2.INTER_NEAREST).astype(bool)
                              for frame in valid])
    pixel_valid = resized_valid & np.isfinite(resized) & (resized > 0)
    normalized = np.where(pixel_valid,
                          np.clip(resized / DEPTH_NORMALIZATION_METERS, 0, 1),
                          np.nan).astype(np.float32)
    return normalized, pixel_valid


def _decode_color(video_path, frame_indices, timestamps, tolerance):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("color_source_unavailable")
    frames = []
    try:
        for index, expected in zip(frame_indices, timestamps):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise ValueError("color_frame_missing")
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not math.isfinite(position) or abs(position - float(expected)) > tolerance:
                raise ValueError("color_pts_mismatch")
            frame = cv2.resize(frame, DEPTH_SIZE, interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return np.stack(frames).astype(np.uint8)


def _clip_arrays(clip):
    depth = np.asarray(clip.get("depth"), dtype=np.float32)
    if depth.ndim != 3 or not len(depth):
        raise ValueError("clip_depth_invalid")
    count = len(depth)
    times = np.asarray(clip.get("timestamps"), dtype=np.float64)
    poses = np.asarray(clip.get("camera_to_world"), dtype=np.float64)
    indices = np.asarray(clip.get("source_frame_indices"))
    valid = clip.get("valid")
    if valid is None:
        valid = np.isfinite(depth) & (depth > 0)
    valid = np.asarray(valid)
    if (times.shape != (count,) or poses.shape != (count, 4, 4)
            or indices.shape != (count,) or indices.dtype.kind not in "iu"
            or valid.shape != depth.shape or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or not np.isfinite(poses).all()
            or np.any(np.diff(indices) != 1)):
        raise ValueError("clip_array_mismatch")
    return depth, valid, times, poses, indices


def _write_clip(training_root, clip, source, policy):
    relative = _training_relative(clip.get("relative_path"))
    clip_id = clip.get("clip_id")
    if not isinstance(clip_id, str):
        raise ValueError("clip_id_missing")
    depth, valid, times, poses, indices = _clip_arrays(clip)
    normalized, pixel_valid = _resize_depth(depth, valid)
    frame_valid = pixel_valid.all(axis=(1, 2))
    samples = build_phase1_samples(dict(clip, timestamps=times, camera_to_world=poses),
                                   frame_valid, policy)
    source_frames = indices[samples["frame_indices"]]
    sample_ids = ["sample_" + digest([clip_id, row.tolist()])[:24]
                  for row in source_frames]
    sample_ids_array = np.asarray(sample_ids,
                                  dtype=f"<U{max((len(value) for value in sample_ids), default=1)}")

    folder = safe_child(training_root, relative)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "depth.npy", normalized)
    np.savez_compressed(folder / "samples.npz",
                        sample_ids=sample_ids_array,
                        frame_indices=samples["frame_indices"].astype(np.int64),
                        timestamps=samples["timestamps"].astype(np.float64),
                        state_goal=samples["state_goal"].astype(np.float32))
    trajectory = {"camera_to_world": poses.astype(np.float32),
                  "timestamps": times.astype(np.float64),
                  "source_frame_indices": indices.astype(np.int64)}
    intrinsics = clip.get("intrinsics")
    if intrinsics is not None:
        trajectory["intrinsics"] = np.asarray(intrinsics, dtype=np.float32)
    np.savez_compressed(folder / "trajectory.npz", **trajectory)

    files = {"depth": relative + "/depth.npy", "samples": relative + "/samples.npz",
             "trajectory": relative + "/trajectory.npz"}
    if bool(policy.get("export_color")):
        source_path = Path(str(source.get("path")
                               or (source.get("aliases") or [""])[0]))
        if not source_path.is_file():
            raise ValueError("color_source_unavailable")
        if sha256(source_path) != source.get("sha256"):
            raise ValueError("color_source_hash_mismatch")
        tolerance = float(policy.get("color_pts_tolerance_seconds", 0.04))
        np.save(folder / "color.npy",
                _decode_color(source_path, indices, times, tolerance))
        files["color"] = relative + "/color.npy"
    return {
        "clip_id": clip_id,
        "video_id": clip["video_id"],
        "relative_path": relative,
        "source_frame_range": [int(clip["source_frame_range"][0]),
                               int(clip["source_frame_range"][1])],
        "analysis_window_id": clip.get("analysis_window_id"),
        "coordinate_domain": clip["coordinate_domain"],
        "split": clip["split"],
        "frames": int(len(normalized)),
        "windows": int(len(sample_ids)),
        "scale_status": clip.get("scale_status", "unknown"),
        "geometry_status": clip.get("geometry_status"),
        "shot_start": clip.get("shot_start"),
        "start_reason": clip.get("start_reason"),
        "end_reason": clip.get("end_reason"),
        "time_gap_threshold_seconds": clip.get("time_gap_threshold_seconds"),
        "files": files,
    }, {"counts": samples["counts"], "rejections": samples["rejections"]}


def write_phase1_training(staging_root, sources, clips, policy):
    """Write the training tree and its manifest; unknown scale is not exported."""
    staging_root = Path(staging_root)
    training_root = staging_root / TRAINING_DIRECTORY
    training_root.mkdir(parents=True, exist_ok=True)
    policy = dict(policy or {})
    source_rows = _source_rows(sources)
    assignment = assign_source_splits(
        [{"group_id": row["video_id"],
          "sample_ids": list(row.get("input_ids") or row["aliases"]),
          "source_sha256": row["video_id"]} for row in source_rows],
        seed=policy.get("split_seed", 0),
        existing_splits=policy.get("existing_splits"))
    for row in source_rows:
        row["split"] = assignment["groups"][row["video_id"]]["split"]
    by_video = {row["video_id"]: row for row in source_rows}
    written, rejected, sampling = [], [], {}
    for clip in sorted(clips, key=lambda item: (item.get("video_id", ""),
                                                item["source_frame_range"][0])):
        if clip.get("scale_status") not in (None, "predicted_metric"):
            rejected.append({"clip_id": clip.get("clip_id"),
                             "reason": "unverified_scale"})
            continue
        source = by_video.get(clip.get("video_id"))
        if source is None:
            raise ValueError("unknown_source_video")
        clip = dict(clip, split=source["split"])
        row, sample_summary = _write_clip(training_root, clip, source, policy)
        written.append(row)
        sampling[row["clip_id"]] = sample_summary
    counts = {"inputs": sum(len(row["aliases"]) for row in source_rows),
              "videos": len(source_rows), "clips": len(written),
              "samples": sum(row["windows"] for row in written)}
    dataset_id = policy.get("dataset_id")
    if not isinstance(dataset_id, str):
        dataset_id = "dataset_" + digest({
            "sources": [row["video_id"] for row in source_rows],
            "clips": [row["clip_id"] for row in written],
            "policy": policy})[:24]
    manifest = {"schema_version": TRAINING_SCHEMA_VERSION,
                "dataset_id": dataset_id, "training_eligible": False,
                "state_kind": "camera_proxy", "goal_kind": "hindsight_terminal",
                "policy": policy,
                "common": {"depth_shape": [96, 160],
                           "depth_dtype": "float32",
                           "depth_normalization": "clip(estimated_meters/20,0,1)",
                           "camera_frame": "OpenCV right-down-forward; x right, y down, z forward",
                           "position_unit": "meter",
                           "velocity_unit": "meter_per_second",
                           "quaternion_order": "wxyz",
                           "quaternion_semantics": "camera-to-estimated-world, not body attitude",
                           "goal_semantics": "hindsight terminal camera position, vg=ag=0",
                           "state_goal_dim": 25,
                           "state_goal_order": ["p0", "v0", "a0", "j0", "q_wxyz",
                                                "pg", "vg", "ag"],
                           "frame_offsets_seconds": policy.get(
                               "frame_offsets_seconds",
                               [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]),
                           "history_seconds": policy.get("history_seconds", 0.5),
                           "state_kind": "camera_proxy",
                           "goal_kind": "hindsight_terminal",
                           "training_eligible": False},
                "models": policy.get("models") or {},
                "sources": source_rows, "clips": written,
                "counts": counts, "files": inventory(training_root)}
    validate_training_manifest(manifest)
    manifest_path = training_root / "dataset.json"
    atomic_json(manifest_path, manifest)
    return {"manifest": manifest, "counts": counts,
            "training_root": str(training_root),
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "rejected_clips": rejected, "sampling": sampling}


def load_phase1_batch(training_root, clip_id, sample_indices, include_color=False):
    """Read only the training tree; reports and review resources are not required."""
    training_root = Path(training_root)
    manifest = read_json(training_root / "dataset.json")
    validate_training_manifest(manifest)
    clip = next((row for row in manifest["clips"] if row["clip_id"] == clip_id), None)
    if clip is None:
        raise ValueError("unknown_clip")
    indices = []
    for value in sample_indices:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("invalid_sample_indices")
        indices.append(value)
    with np.load(safe_child(training_root, clip["files"]["samples"]),
                 allow_pickle=False) as samples:
        total = len(samples["frame_indices"])
        if any(not 0 <= value < total for value in indices):
            raise ValueError("sample_index_out_of_range")
        frame_indices = samples["frame_indices"][indices]
        state_goal = samples["state_goal"][indices]
        sample_ids = samples["sample_ids"][indices]
        timestamps = samples["timestamps"][indices]
    depth = np.load(safe_child(training_root, clip["files"]["depth"]), mmap_mode="r")
    selected = np.asarray(depth[frame_indices])
    result = {"depth": selected[:, :, None, :, :],
              "state_goal": state_goal, "sample_ids": sample_ids,
              "frame_indices": frame_indices, "timestamps": timestamps}
    if include_color:
        color_path = clip["files"].get("color")
        if not color_path:
            raise ValueError("color_not_available")
        color = np.load(safe_child(training_root, color_path), mmap_mode="r")
        selected_color = np.asarray(color[frame_indices])
        result["color"] = np.transpose(selected_color, (0, 1, 4, 2, 3))
    return result
