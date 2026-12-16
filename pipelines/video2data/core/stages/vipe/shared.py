


import shutil


import tempfile

from contextlib import contextmanager

from pathlib import Path


import numpy as np


from video2data.core.shared.storage.local import atomic_json, read_json, digest, inventory, check_files, sha256


from video2data.core.shared.io.video import extract_clip


def segment_cache(folder, source, segment, model, stage):
    # Scoped to this immutable code/config run, never a cross-version cache.
    return folder.parents[3]/"checkpoint_parts"/source["sample_id"]/stage/digest([source,segment,model])


def restore_part(cache, output, require_mode=None):
    """Reuse a verified cached shot; depth mode additionally requires its prediction manifest."""
    if not (cache/"receipt.json").exists():return None
    receipt=read_json(cache/"receipt.json")
    try:check_files(cache/"files",receipt["files"])
    except (OSError,ValueError):return None
    result=receipt["result"]
    if result["execution"]!="succeeded":return None
    if require_mode is not None:
        saved_mode=result.get("artifact_mode","pose_only")
        if saved_mode!=require_mode:return None
        if require_mode=="depth_pose":
            manifest=cache/"files"/"prediction"/"prediction.json"
            if (not manifest.is_file()
                    or result.get("prediction_manifest_sha256")!=sha256(manifest)):
                return None
    shutil.copytree(cache/"files",output,dirs_exist_ok=True)
    return receipt["result"]


def save_part(cache, output, result):
    if result["execution"]!="succeeded":return
    shutil.copytree(output,cache/"files",dirs_exist_ok=True)
    atomic_json(cache/"receipt.json",dict(result=result,files=inventory(cache/"files")))


def validate_pose(c2w, intrinsics, indexes, frame_count):
    c2w, intrinsics, indexes = np.asarray(c2w), np.asarray(intrinsics), np.asarray(indexes)
    n = len(indexes)
    if not n or c2w.shape != (n, 4, 4) or intrinsics.shape != (n, 4):
        raise ValueError("pose_intrinsics_index_count_mismatch")
    if not np.issubdtype(indexes.dtype, np.integer) or (indexes < 0).any() or (indexes >= frame_count).any() or (np.diff(indexes) <= 0).any():
        raise ValueError("pose_frame_index_invalid")
    if not np.isfinite(c2w).all() or not np.isfinite(intrinsics).all():
        raise ValueError("nonfinite_pose_or_intrinsics")
    rot = c2w[:, :3, :3]
    if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=.005) or not np.allclose(np.linalg.det(rot), 1, atol=.005):
        raise ValueError("rotation_matrix_invalid")
    if not np.allclose(c2w[:, 3], [0, 0, 0, 1]) or (intrinsics[:, :2] <= 0).any():
        raise ValueError("pose_homogeneous_or_focal_invalid")
    return c2w, intrinsics, indexes


def pose_result(c2w, intrinsics, indexes, pts, origin):
    c2w, intrinsics, indexes = validate_pose(c2w, intrinsics, indexes, len(pts))
    displacement = np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1)
    median = float(np.median(displacement)) if len(displacement) else 0
    jumps = np.where(displacement > max(median * 10, 1e-6))[0].tolist()
    rows = [dict(source_frame_index=int(index), source_pts_seconds=pts[index],
                 c2w=matrix.tolist(), position=matrix[:3, 3].tolist(), intrinsics=intr.tolist())
            for index, matrix, intr in zip(indexes, c2w, intrinsics)]
    return dict(execution="succeeded", status="needs_review", origin=origin, rows=rows,
        pose_format="c2w_4x4", camera_axes="OpenCV_right_down_forward",
        scale="source_native_unvalidated", metric_ground_truth=False, action_ground_truth=False,
        jump_candidate_rows=jumps, extrapolation=False,
        validation_scope="numeric_and_frame_mapping_not_physical_ground_truth")


def units(plan):
    """New inference windows, or immutable legacy segment records."""
    return plan.get("windows", plan.get("segments", []))


def unit_id(record):
    return record.get("window_id") or record.get("analysis_window_id") or record["segment_id"]


def unit_reference(record):
    key = "analysis_window_id" if "window_id" in record or "analysis_window_id" in record else "segment_id"
    return {key: unit_id(record)}


@contextmanager
def inference_video(source, window, qc, segment_dir, output, long_edge=0):
    """ViPE-only temporary media. Dataset clips are not exported here."""
    if "window_id" not in window:  # Old frozen records retain their original layout.
        yield segment_dir / window["media"]
        return
    stream = qc.get("stream") or {}
    source_size = ((stream["width"], stream["height"])
                   if "width" in stream and "height" in stream else None)
    full_window = (window["start_frame"] == 0
                   and window["end_frame_exclusive"] == len(qc["pts"]))
    if full_window and (long_edge == 0 or
                        (source_size is not None and max(source_size) <= long_edge)):
        yield Path(source["path"])
        return
    with tempfile.TemporaryDirectory(prefix="model-input-", dir=output) as tmp:
        path = Path(tmp) / (window["window_id"] + ".mp4")
        extract_clip(source["path"], path, window["start_frame"], window["end_frame_exclusive"],
                     long_edge=long_edge, source_size=source_size)
        yield path

