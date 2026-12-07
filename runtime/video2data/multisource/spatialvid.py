"""Small source-sidecar importer; does not estimate pose or admit training.

Current source contracts:
https://github.com/NJU-3DV/SpatialVID/blob/main/utils/pack_clip_assets.py
https://github.com/NJU-3DV/SpatialVID/blob/main/utils/quat_to_mat.py
"""
import io
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from video2data.common.storage.local import canonical, local_path, safe_child
from video2data.multisource.operators import write_once, json_once, validate_frame_pts

ROLE_ALIASES = {"caption": "caption", "indexes": "indexes", "frame_index": "indexes",
                "frame_indexes": "indexes", "pose": "pose", "camera_pose": "pose",
                "intrinsics": "intrinsics", "instructions": "instructions",
                "motion_annotations": "instructions"}
REQUIRED = ("caption", "indexes", "pose", "intrinsics")
IMPORTER_VERSION = "0.2.0"


def parse_indexes(text):
    """Column two is the source video frame; column one stays an opaque label."""
    rows = []
    previous = -1
    declared_count = None
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        if raw_line.lstrip().startswith('#'):
            header = re.fullmatch(r'\s*#\s*total\s+(\d+)\s+indexes\s*', raw_line)
            if header:
                count = int(header.group(1))
                if declared_count is not None and declared_count != count:
                    raise ValueError('indexes_conflicting_declared_counts')
                declared_count = count
            continue
        parts = raw_line.split()
        if len(parts) != 2:
            raise ValueError("indexes_requires_two_columns")
        try:
            index = int(parts[1])
        except ValueError as error:
            raise ValueError("indexes_source_frame_not_integer") from error
        if index < 0 or index <= previous:
            raise ValueError("indexes_not_strictly_increasing")
        rows.append({"annotation_row_index": len(rows), "source_annotation_label": parts[0],
                     "source_video_frame_index": index, "source_line_number": line_number,
                     "source_line": raw_line})
        previous = index
    if not rows:
        raise ValueError("indexes_empty")
    if declared_count is not None and declared_count != len(rows):
        raise ValueError('indexes_declared_count_mismatch')
    return rows


def paired_assets(item, assets):
    meta = item.get("source_metadata", {})
    clip = meta.get("clip_id")
    if not isinstance(clip, str) or not clip:
        raise ValueError("spatialvid_clip_id_required")
    result = {}
    for asset in assets:
        role = ROLE_ALIASES.get(asset.get("role"))
        ameta = asset.get("source_metadata", {})
        if role is None or ameta.get("clip_id") != clip:
            continue
        for key in ("group_id", "source_version"):
            left = meta.get(key)
            right = ameta.get(key, asset.get(key))
            if left is not None and right is not None and left != right:
                raise ValueError("spatialvid_pair_group_or_version_mismatch")
        if role in result:
            raise ValueError("spatialvid_sidecar_ambiguous:" + role)
        path = local_path(asset["source_uri"])
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32*1024**2:
            raise ValueError("spatialvid_sidecar_unsafe_or_too_large")
        # Validate and consume the same bytes; no second unpinned read after hashing.
        payload = path.read_bytes()
        if len(payload) > 32*1024**2 or hashlib.sha256(payload).hexdigest() != asset["sha256"]:
            raise ValueError("spatialvid_sidecar_hash_mismatch")
        result[role] = (asset, path, payload)
    for role in REQUIRED:
        if role not in result:
            raise ValueError("spatialvid_sidecar_missing:" + role)
    return result


def import_one(item, assets, output):
    paired = paired_assets(item, assets)
    folder = safe_child(Path(output), item["sample_id"])
    folder.mkdir(parents=True, exist_ok=True)
    source_pts_file = folder / "source_pts.json"
    if not source_pts_file.is_file():
        raise ValueError("spatialvid_original_video_pts_required")
    source_pts = json.loads(source_pts_file.read_text())
    pts_records = validate_frame_pts([{"best_effort_timestamp_time": p} for p in source_pts])
    indexes_text = paired["indexes"][2].decode("utf-8")
    rows = parse_indexes(indexes_text)
    poses = np.load(io.BytesIO(paired["pose"][2]), allow_pickle=False)
    intrinsics = np.load(io.BytesIO(paired["intrinsics"][2]), allow_pickle=False)
    if poses.ndim != 2 or poses.shape != (len(rows), 7):
        raise ValueError("spatialvid_pose_requires_current_n7_w2c_contract")
    if intrinsics.shape != (len(rows), 4):
        raise ValueError("spatialvid_intrinsics_n4_count_mismatch")
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("spatialvid_pose_or_intrinsics_nonfinite")
    if (np.abs(np.linalg.norm(poses[:, 3:7], axis=1)-1) > .02).any():
        raise ValueError("spatialvid_pose_quaternion_not_unit")
    if (intrinsics[:, :2] <= 0).any():
        raise ValueError("spatialvid_focal_length_nonpositive")
    if rows[-1]["source_video_frame_index"] >= len(pts_records):
        raise ValueError("spatialvid_index_outside_decoded_video")
    caption = json.loads(paired["caption"][2].decode("utf-8"))
    if not isinstance(caption, dict) or not caption:
        raise ValueError("spatialvid_caption_must_be_nonempty_object")
    instructions = None
    if "instructions" in paired:
        instructions = json.loads(paired["instructions"][2].decode("utf-8"))
        if not isinstance(instructions, dict):
            raise ValueError("spatialvid_raw_instructions_must_be_object")
    for role, (asset, path, payload) in paired.items():
        suffix = ".npy" if role in {"pose", "intrinsics"} else ".txt" if role == "indexes" else ".json"
        write_once(folder / "spatialvid_source" / (role + suffix), payload)
    source_ids = {role: asset["asset_id"] for role, (asset, _, _) in paired.items()}
    for row in rows:
        row.update(source_video_asset_id=item["source_asset_id"],
                   source_pts_seconds=pts_records[row["source_video_frame_index"]]["source_pts_seconds"],
                   pose_row_index=row["annotation_row_index"], intrinsics_row_index=row["annotation_row_index"],
                   pose_asset_id=source_ids["pose"], indexes_asset_id=source_ids["indexes"],
                   intrinsics_asset_id=source_ids["intrinsics"],
                   correspondence="source_provided_original_frame_index_not_model_24fps_index")
    npz = io.BytesIO()
    np.savez_compressed(npz, source_frame_index=np.array([r["source_video_frame_index"] for r in rows], dtype=np.int64),
                        source_pose_w2c_tx_ty_tz_qx_qy_qz_qw=poses,
                        normalized_intrinsics_fx_fy_cx_cy=intrinsics)
    write_once(folder / "spatialvid_sidecars.npz", npz.getvalue())
    write_once(folder / "spatialvid_frame_mapping.jsonl", b"".join(canonical(row)+b"\n" for row in rows))
    json_once(folder / "spatialvid_source_annotations.json", {"caption": caption, "instructions_raw": instructions,
        "instruction_index_basis": "unconfirmed", "annotation_generation": "source_provided_not_regenerated",
        "vlm_called": False, "source_asset_ids": source_ids})
    clip = item["source_metadata"]["clip_id"]
    item["spatialvid_info"] = {"status": "source_imported", "clip_id": clip,
        "importer_version": IMPORTER_VERSION,
        "source_asset_ids": source_ids, "annotated_frame_count": len(rows), "original_frame_count": len(pts_records),
        "sidecar_archive": f"media/{item['sample_id']}/spatialvid_sidecars.npz",
        "frame_mapping": f"media/{item['sample_id']}/spatialvid_frame_mapping.jsonl",
        "pose_origin": "source_provided_derived_camera_estimate", "metric_ground_truth": False,
        "pose_transform_direction": "w2c", "quaternion_order": "xyzw", "camera_axes": "OpenCV_right_down_forward",
        "translation_unit": "source_native_scale_unverified", "flight_control_truth": False,
        "instruction_index_basis": "unconfirmed", "inverse_depth_imported": False,
        "license_policy": "noncommercial_restricted_review_only"}
    item["alignment_info"] = {"status": "source_index_paired", "basis": "indexes_txt_second_column_to_original_video_pts",
        "annotated_frame_count": len(rows), "model_proxy_pose_sync": "not_performed",
        "pose_asset_id": source_ids["pose"], "indexes_asset_id": source_ids["indexes"],
        "metric_scale_validated": False, "time_sync_performed": False}
    item["annotation_info"] = {"status": "source_imported", "source_asset_ids": source_ids,
        "caption_fields": sorted(caption), "vlm_called": False, "business_annotation": "not_run",
        "action_labels": "camera_motion_annotation_only_not_flight_commands", "instruction_index_basis": "unconfirmed"}
    item["annotation_status"] = "source_imported"
    item["modalities"] = sorted(set(item.get("modalities", [])) | {"caption", "derived_camera_pose", "intrinsics"})
    item["geometry_files"] = [f"media/{item['sample_id']}/spatialvid_sidecars.npz"]
    return item


def import_spatialvid(items, assets, output):
    """Import same-clip sidecars; sidecar failure does not reject readable RGB."""
    results = []
    for original in items:
        item = dict(original)
        item["training_eligible"] = False
        item["usage_eligibility"] = {**item.get("usage_eligibility", {}), "video_wm": "blocked",
                                     "geometry_wm": "blocked", "action_wma": "blocked"}
        if not item.get("is_valid", False):
            item["spatialvid_info"] = {"status": "not_run", "reason": "source_video_not_valid"}
            results.append(item)
            continue
        try:
            item = import_one(item, assets, output)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            reason = str(error) if isinstance(error, ValueError) and str(error).startswith(("spatialvid_", "indexes_", "source_pts_")) else "spatialvid_source_sidecar_unreadable"
            item["spatialvid_info"] = {"status": "needs_review", "reason": reason,
                                      "clip_id": item.get("source_metadata", {}).get("clip_id")}
            item["annotation_info"] = {"status": "needs_review", "reason": reason, "vlm_called": False,
                                       "action_labels": "not_provided"}
            item["alignment_info"] = {"status": "blocked", "reason": reason}
        results.append(item)
    return results
