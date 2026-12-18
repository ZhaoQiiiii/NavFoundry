"""Sequence writer: unclipped depth, camera p/q and source PTS.

The writer reads only verified prediction receipts from a managed snapshot.
It never resizes depth, clips it to a training range, builds windows, fabricates
derivatives or writes a goal. A sequence record is the completion marker and is
written last; a sequence without a record is not a complete sequence.
"""

import math
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from video2data.core.shared.storage.local import (
    atomic_json,
    safe_child,
    sha256,
)
from shared.sequence_reader.coordinates import (
    CAMERA_SUBJECT_AXES,
    ESTIMATED_GRAVITY_AXES,
    mean_camera_up,
    rotation_to_z_up,
)
from shared.sequence_reader.normalize import normalize_pose_sequence
from shared.sequence_export import build_index
from video2data.core.shared.contracts.sequence_bundle import (
    SEQUENCE_RECORD_SCHEMA_VERSION,
    build_sequence_identity,
    build_source_rows,
)
from video2data.core.stages.export.source_splits import assign_source_splits

DEPTH_CHUNK_FRAMES = 32
ROTATION_ATOL = 1e-3
QUATERNION_ATOL = 1e-4


def source_metadata_view(metadata):
    """Keep only the small display metadata carried by the minimal index."""
    if not isinstance(metadata, dict):
        return None
    view = {}
    for key in ("title", "width", "height", "fps"):
        value = metadata.get(key)
        if key == "title":
            if isinstance(value, str) and value.strip():
                view[key] = value
        elif key in {"width", "height"}:
            if (isinstance(value, int) and not isinstance(value, bool)
                    and value > 0):
                view[key] = value
        elif (isinstance(value, (int, float))
              and not isinstance(value, bool)
              and math.isfinite(float(value)) and float(value) > 0):
            view[key] = value
    return view or None


def source_display_row(row):
    """Project one grouped source row onto the minimal index fields."""
    display = {"source_id": row["video_id"],
               "video_id": row["video_id"], "split": row["split"]}
    origin_name = row.get("origin_name")
    if isinstance(origin_name, str) and origin_name.strip():
        display["origin_name"] = origin_name
    metadata = source_metadata_view(row.get("source_metadata"))
    if metadata is not None:
        display["metadata"] = metadata
    return display


def sequence_source_rows(sources):
    """Group raw inputs by content identity, or accept already grouped rows."""
    grouped = all(isinstance(row, dict) and "video_id" in row
                  and "aliases" in row for row in sources)
    if grouped:
        rows = []
        for row in sources:
            copied = dict(row)
            copied.setdefault("sha256", copied["video_id"])
            copied.setdefault("input_ids", [])
            rows.append(copied)
    else:
        rows = build_source_rows(sources)
    incoming = {row.get("sha256"): row for row in sources
                if isinstance(row, dict)}
    for row in rows:
        original = incoming.get(row["video_id"]) or {}
        for key in ("origin_name", "source_metadata"):
            if row.get(key) is None and original.get(key) is not None:
                row[key] = original[key]
        if not row.get("origin_name"):
            aliases = row.get("aliases") or []
            if aliases:
                row["origin_name"] = Path(str(aliases[0])).name
    seen = set()
    for row in rows:
        if row["video_id"] in seen:
            raise ValueError("duplicate_source_video")
        seen.add(row["video_id"])
    return rows


def clip_arrays(clip):
    """Validate and return the prediction arrays carried by one clip."""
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
            or valid.shape != depth.shape
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or not np.isfinite(poses).all()
            or np.any(indices < 0)
            or (count > 1 and np.any(np.diff(indices) != 1))):
        raise ValueError("clip_array_mismatch")
    return depth, valid.astype(bool), times, poses, indices.astype(np.int64)


def decompose_camera_to_world(poses):
    """Validate c2w rotations and decompose them into p and wxyz q."""
    rotations = poses[:, :3, :3]
    if (not np.allclose(rotations.transpose(0, 2, 1) @ rotations,
                        np.eye(3), atol=ROTATION_ATOL, rtol=0)
            or not np.allclose(np.linalg.det(rotations), 1.0,
                               atol=ROTATION_ATOL, rtol=0)
            or not np.allclose(poses[:, 3, :], [0.0, 0.0, 0.0, 1.0],
                               atol=1e-6, rtol=0)):
        raise ValueError("invalid_camera_rotation")
    xyzw = Rotation.from_matrix(rotations).as_quat()
    q = np.concatenate([xyzw[:, 3:4], xyzw[:, :3]], axis=1)
    norms = np.linalg.norm(q, axis=1)
    if bool(np.any(norms <= 0)) or not bool(np.allclose(
            norms, 1.0, atol=QUATERNION_ATOL, rtol=0)):
        raise ValueError("invalid_camera_rotation")
    q = q / norms[:, None]
    for row in range(1, len(q)):
        if float(np.dot(q[row], q[row - 1])) < 0.0:
            q[row] = -q[row]
    return poses[:, :3, 3].copy(), q


def verified_image_geometry(receipt, depth_shape):
    """Return a verified full-image-resize receipt, or None when absent."""
    if receipt is None:
        return None
    if not isinstance(receipt, dict):
        raise ValueError("image_geometry_unverified")
    if receipt.get("transform") != "full_image_resize":
        raise ValueError("unsupported_image_geometry_transform")
    if receipt.get("verified") is not True \
            or receipt.get("intrinsics_space") != "depth_pixels":
        raise ValueError("image_geometry_unverified")
    depth_size = receipt.get("depth_size")
    expected = [int(depth_shape[1]), int(depth_shape[2])]
    if not isinstance(depth_size, list) or depth_size != expected:
        raise ValueError("image_geometry_depth_size_mismatch")
    source_size = receipt.get("source_size")
    if (not isinstance(source_size, list) or len(source_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int)
                   or value <= 0 for value in source_size)):
        raise ValueError("image_geometry_unverified")
    evidence = receipt.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("image_geometry_unverified")
    return receipt


def write_depth_atomic(path, depth, valid):
    temp = path.with_name(path.stem + ".tmp.npy")
    target = np.lib.format.open_memmap(
        temp, mode="w+", dtype=np.float32, shape=depth.shape)
    try:
        for start in range(0, len(depth), DEPTH_CHUNK_FRAMES):
            stop = min(start + DEPTH_CHUNK_FRAMES, len(depth))
            chunk = np.asarray(depth[start:stop], dtype=np.float32)
            mask = valid[start:stop]
            if bool(np.any(np.isinf(chunk))):
                raise ValueError("invalid_valid_depth")
            if bool(np.any(mask & ~np.isfinite(chunk))) \
                    or bool(np.any(mask & (chunk <= 0))):
                raise ValueError("invalid_valid_depth")
            target[start:stop] = np.where(mask, chunk, np.nan)
        target.flush()
    finally:
        del target
    os.replace(temp, path)


def write_array_atomic(path, values):
    temp = path.with_name(path.stem + ".tmp" + path.suffix)
    np.save(temp, values)
    os.replace(temp, path)


def write_trajectory_atomic(path, payload):
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez(temp, **payload)
    os.replace(temp, path)


def _source_signature(path):
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns, "device": stat.st_dev,
            "inode": stat.st_ino}


def verified_source_sha(source, cache):
    """Return the verified source SHA, reusing an unchanged stat signature."""
    video_path = Path(str(source.get("path")
                          or (source.get("aliases") or [""])[0]))
    if not video_path.is_file():
        raise ValueError("color_source_unavailable")
    resolved = str(video_path.resolve())
    expected = source.get("sha256")
    before = _source_signature(video_path)
    cached = cache.get(resolved)
    if cached is not None \
            and cached.get("expected_sha256") == expected \
            and cached.get("signature") == before:
        return cached["sha256"]
    digest = sha256(video_path)
    after = _source_signature(video_path)
    if before != after or digest != expected:
        raise ValueError("color_source_hash_mismatch")
    cache[resolved] = {"path": resolved, "expected_sha256": expected,
                       "signature": after, "sha256": digest}
    return digest


def decode_color_rows(video_path, indices, timestamps, height, width,
                      tolerance):
    """Decode the clip's source rows and resize each frame to the depth grid."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("color_source_unavailable")
    try:
        frames = []
        for index, expected in zip(indices, timestamps):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise ValueError("color_frame_missing")
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not math.isfinite(position) \
                    or abs(position - float(expected)) > tolerance:
                raise ValueError("color_pts_mismatch")
            frame = cv2.resize(frame, (width, height),
                               interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return np.stack(frames).astype(np.uint8)


def write_rgb_atomic(path, source, indices, timestamps, height, width,
                     tolerance, verified_sources=None):
    video_path = Path(str(source.get("path")
                          or (source.get("aliases") or [""])[0]))
    if not video_path.is_file():
        raise ValueError("color_source_unavailable")
    if verified_sources is None:
        verified_sources = {}
    verified_source_sha(source, verified_sources)
    color = decode_color_rows(video_path, indices, timestamps,
                              height, width, tolerance)
    entry = verified_sources[str(video_path.resolve())]
    if _source_signature(video_path) != entry["signature"]:
        raise ValueError("color_source_hash_mismatch")
    temp = path.with_name(path.stem + ".tmp.npy")
    np.save(temp, color)
    os.replace(temp, path)


def measured_fps(timestamps):
    diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
    return float(1.0 / np.median(diffs))


def write_sequence_meta(folder, timestamps, height, width, coordinate_domain,
                        intrinsics_source, native_intrinsics,
                        world_from_sequence):
    meta = {
        "depth_scale_m": 1.0,
        "depth_invalid_value": "nan",
        "timestamps_unit": "seconds",
        "time_sampling": "source_pts",
        "fps": measured_fps(timestamps),
        "state_frame": "world",
        "coordinate_domain": coordinate_domain,
        "pose_subject": "camera",
        "subject_axes": CAMERA_SUBJECT_AXES,
        "reference_axes": ESTIMATED_GRAVITY_AXES,
        "orientation_order": "wxyz",
        "orientation_semantics": "reference_from_subject",
        "scale_status": "predicted_metric",
        "ground_truth_fields": [],
        "state_sources": {"p": "vipe_estimated", "q": "vipe_estimated"},
        "world_from_sequence": world_from_sequence,
        "camera": {
            "width": int(width),
            "height": int(height),
            "intrinsics_source": intrinsics_source,
            "body_extrinsics": None,
        },
    }
    if native_intrinsics:
        meta["camera"]["native_intrinsics_space"] = "unverified"
    atomic_json(folder / "meta.json", meta)
    return meta


def write_sequence_record(folder, identity, clip, frames, record_color):
    files = {}
    for name in ("depth.npy", "trajectory.npz", "timestamps.npy", "meta.json"):
        path = folder / name
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    if record_color:
        path = folder / "rgb.npy"
        files["rgb.npy"] = {"bytes": path.stat().st_size,
                            "sha256": sha256(path)}
    record = {
        "schema": SEQUENCE_RECORD_SCHEMA_VERSION,
        "status": "ok",
        "producer": "video2data",
        "sequence_id": identity["sequence_id"],
        "source_sha256": clip["video_id"],
        "source_frame_range": [int(clip["source_frame_range"][0]),
                               int(clip["source_frame_range"][1])],
        "analysis_window_id": clip["analysis_window_id"],
        "coordinate_domain": clip["coordinate_domain"],
        "frames": int(frames),
        "record_color": bool(record_color),
        "files": files,
    }
    atomic_json(folder / "record.json", record)
    return record


def write_sequence_data(staging_root, sources, clips, policy):
    """Write sequence data and return the unwritten index and counts."""
    staging_root = Path(staging_root)
    sequences_root = staging_root
    sequences_root.mkdir(parents=True, exist_ok=True)
    policy = dict(policy or {})
    export_color = bool(policy.get("export_color"))
    tolerance = float(policy.get("color_pts_tolerance_seconds", 0.04))
    source_rows = sequence_source_rows(sources)
    assignment = assign_source_splits(
        [{"group_id": row["video_id"],
          "sample_ids": list(row.get("input_ids") or row["aliases"]),
          "source_sha256": row["video_id"]} for row in source_rows],
        seed=policy.get("split_seed", 0),
        existing_splits=policy.get("existing_splits"))
    for row in source_rows:
        row["split"] = assignment["groups"][row["video_id"]]["split"]
    by_video = {row["video_id"]: row for row in source_rows}

    written, rejected, seen = [], [], set()
    verified_sources = {}
    for clip in sorted(clips, key=lambda item: (
            item.get("video_id", ""), item["source_frame_range"][0])):
        identity = build_sequence_identity(
            clip.get("video_id"), clip.get("source_frame_range"),
            clip.get("analysis_window_id"), clip.get("coordinate_domain"))
        source = by_video.get(clip.get("video_id"))
        if source is None:
            raise ValueError("unknown_source_video")
        if clip.get("scale_status") != "predicted_metric":
            rejected.append({
                "sequence_id": identity["sequence_id"],
                "video_id": clip["video_id"],
                "source_frame_range": list(clip["source_frame_range"]),
                "reason": "unverified_scale",
            })
            continue
        depth, valid, times, poses, indices = clip_arrays(clip)
        source_start, source_end = clip["source_frame_range"]
        if int(indices[0]) != int(source_start) \
                or int(indices[-1]) != int(source_end) - 1:
            raise ValueError("clip_source_range_mismatch")
        if len(times) < 2:
            rejected.append({
                "sequence_id": identity["sequence_id"],
                "video_id": clip["video_id"],
                "source_frame_range": list(clip["source_frame_range"]),
                "reason": "too_few_frames",
            })
            continue
        if identity["sequence_id"] in seen:
            raise ValueError("duplicate_sequence_id")
        seen.add(identity["sequence_id"])
        receipt = verified_image_geometry(clip.get("image_geometry"),
                                          depth.shape)
        if export_color and receipt is None:
            raise ValueError("image_geometry_unverified")
        p, q = decompose_camera_to_world(poses)
        up_rotation = rotation_to_z_up(mean_camera_up(q))
        normalized, world_from_sequence = normalize_pose_sequence(p, q)
        up_transform = np.eye(4, dtype=np.float64)
        up_transform[:3, :3] = up_rotation
        world_from_sequence = (
            up_transform @ np.asarray(world_from_sequence, dtype=np.float64)
        ).tolist()
        p, q = normalized["p"], normalized["q"]

        folder = safe_child(sequences_root, identity["relative_path"])
        folder.mkdir(parents=True, exist_ok=True)
        write_depth_atomic(folder / "depth.npy", depth, valid)
        write_array_atomic(folder / "timestamps.npy", times)

        trajectory = {"p": p, "q": q,
                      "source_frame_indices": indices.astype(np.int64)}
        intrinsics = clip.get("intrinsics")
        intrinsics_source = "unavailable"
        native_intrinsics = False
        if intrinsics is not None:
            intrinsics = np.asarray(intrinsics)
            if (intrinsics.shape != (len(times), 3, 3)
                    or intrinsics.dtype.kind != "f"
                    or not np.isfinite(intrinsics).all()
                    or bool(np.any(intrinsics[:, 0, 0] <= 0))
                    or bool(np.any(intrinsics[:, 1, 1] <= 0))):
                raise ValueError("invalid_intrinsics")
            if receipt is not None:
                trajectory["intrinsics"] = intrinsics
                intrinsics_source = "trajectory"
            else:
                trajectory["native_intrinsics"] = intrinsics
                native_intrinsics = True
        write_trajectory_atomic(folder / "trajectory.npz", trajectory)

        height, width = depth.shape[1], depth.shape[2]
        write_sequence_meta(folder, times, height, width,
                            clip["coordinate_domain"], intrinsics_source,
                            native_intrinsics, world_from_sequence)
        record_color = False
        if export_color:
            write_rgb_atomic(
                folder / "rgb.npy", source, indices, times, height, width,
                tolerance, verified_sources)
            record_color = True
        write_sequence_record(folder, identity, clip, len(times), record_color)

        relative = identity["relative_path"]
        written.append({
            "sequence_id": identity["sequence_id"],
            "source_id": clip["video_id"],
            "video_id": clip["video_id"],
            "relative_path": relative,
            "split": source["split"],
            "source_frame_range": [int(clip["source_frame_range"][0]),
                                   int(clip["source_frame_range"][1])],
            "frames": int(len(times)),
            "record_color": bool(record_color),
        })

    index = build_index(
        producer="video2data",
        dataset_id=policy.get("dataset_id", "dataset_" + "0" * 24),
        sources=[source_display_row(row) for row in source_rows],
        sequences=written,
    )
    return {"index": index, "counts": index["counts"],
            "rejected_sequences": rejected}
