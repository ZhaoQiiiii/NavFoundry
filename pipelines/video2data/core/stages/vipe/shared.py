


import shutil


import tempfile

from contextlib import contextmanager

from pathlib import Path


import numpy as np


from video2data.core.shared.storage.local import atomic_json, read_json, digest, inventory, check_files, sha256


from video2data.core.shared.io.video import extract_clip


from video2data.core.shared.contracts.vipe_units import (
    unit_id,
    unit_reference,
    units,
    validate_pose,
)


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

