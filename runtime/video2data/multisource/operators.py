"""CPU operators for small public-media workflow validation, not model training."""
from pathlib import Path
import json
import math
import shutil
import subprocess
import numpy as np
from PIL import Image
from video2data.common.storage.local import atomic_json, atomic_bytes, canonical, digest, sha256, inventory, safe_child


def write_once(path, payload):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("immutable_output_conflict")
        return
    atomic_bytes(path, payload)


def json_once(path, value):
    write_once(path, canonical(value) + b"\n")


def run_checked(command):
    result = subprocess.run(command, capture_output=True, check=False, timeout=120)
    if result.returncode:
        raise ValueError("media_command_failed")
    return result.stdout


def validate_frame_pts(frames, label="source"):
    """Preserve decoded-frame enumeration; never drop PTS and shift indices."""
    if not frames:
        raise ValueError(label + "_pts_empty")
    result = []
    previous = None
    for original_index, frame in enumerate(frames):
        raw = frame.get("best_effort_timestamp_time")
        if raw is None:
            raise ValueError(label + "_pts_missing")
        try:
            value = float(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(label + "_pts_nonfinite") from error
        if not math.isfinite(value):
            raise ValueError(label + "_pts_nonfinite")
        if previous is not None and value <= previous:
            raise ValueError(label + "_pts_nonmonotonic")
        result.append({"source_frame_index": original_index, "source_pts_seconds": raw,
                       "pts_float": value})
        previous = value
    return result


def map_model_pts(source_frames, model_frames):
    source = validate_frame_pts(source_frames, "source")
    model = validate_frame_pts(model_frames, "model")
    source_origin, model_origin = source[0]["pts_float"], model[0]["pts_float"]
    mapping = []
    for index, frame in enumerate(model):
        target_source_time = source_origin + frame["pts_float"] - model_origin
        nearest = min(source, key=lambda row: abs(row["pts_float"] - target_source_time))
        mapping.append({"model_frame_index": index, "model_time_s": frame["pts_float"],
                        "source_frame_index": nearest["source_frame_index"],
                        "source_pts_seconds": nearest["source_pts_seconds"],
                        "source_time_origin_s": source_origin, "model_time_origin_s": model_origin,
                        "target_source_time_s": target_source_time,
                        "mapping_delta_s": abs(nearest["pts_float"] - target_source_time),
                        "mapping_method": "nearest_source_pts_candidate", "exact_decode_identity_verified": False})
    return mapping


def register(config):
    assets, items, seen = [], [], {}
    root = Path(config["root"]).resolve()
    for source in config["inputs"]:
        path = Path(source["path"])
        if path.is_symlink() or not path.is_file() or path.resolve().is_relative_to(root):
            raise ValueError("unsafe_or_missing_input")
        checksum = sha256(path)
        if checksum != source["sha256"]:
            raise ValueError("source_sha256_mismatch")
        asset = {"asset_id": "asset_" + checksum, "source_uri": path.resolve().as_uri(),
                 "sha256": checksum, "size": path.stat().st_size, "format": path.suffix.lower(),
                 "readonly": True, "origin_url": source["source_url"], "source_version": source["source_version"],
                 "license": source["license"], "license_evidence": source["license_evidence"],
                 "role": source.get("role", "image"),
                 "source_metadata": {k: v for k, v in source.items() if k not in {"path", "sha256"}}}
        assets.append(asset)
        if asset["role"] not in {"image", "video", "rgb"}:
            continue
        duplicate = seen.get(checksum)
        seen.setdefault(checksum, asset["asset_id"])
        episode = "episode_" + digest({"asset": checksum, "source": config["dataset_name"], "workflow": config["adapter"]})
        sample = episode
        if config["adapter"] == "rgbd_geometry" or config.get("episode_grouping") == "source_episode_key":
            episode = "episode_" + digest({"source": config["dataset_name"],
                "episode_key": source["episode_key"],
                "source_version": source.get("source_group_version", source["source_version"])})
            sample = "sample_" + digest({"episode": episode, "asset": checksum, "frame_index": source["frame_index"]})
        items.append({"sample_id": sample, "episode_id": episode, "source_asset_id": asset["asset_id"],
            "source_uri": asset["source_uri"], "source_url": asset["origin_url"], "file_path": str(path.resolve()),
            "data_source": config["dataset_name"], "data_type": "image" if asset["role"] == "rgb" else asset["role"],
            "modalities": [asset["role"]], "mission_id": None,
            "time_range_ns": None, "coordinate_frames": {"status": "not_provided"},
            "calibration": {"status": "not_provided"}, "synchronization": "not_applicable_single_modality",
            "is_valid": duplicate is None, "invalid_reason": [] if duplicate is None else [{"code": "exact_duplicate", "duplicate_of": duplicate}],
            "quality_status": "pending", "rights_status": config.get("rights_status", "needs_review"),
            "training_eligible": False, "annotation_status": "not_run",
            "source_metadata": asset["source_metadata"]})
        if duplicate is not None:
            items[-1]["sample_id"] = episode + "_duplicate_" + digest(source["source_url"])[:12]
    if not items:
        raise ValueError("no_media_items_registered")
    return {"schema_version": "multisource-1.0", "assets": assets, "items": items}


def quality_and_convert(item, output, adapter, parameters):
    if not item["is_valid"]:
        return dict(item)
    result = dict(item)
    folder = Path(output) / item["sample_id"]
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if item["data_type"] == "image":
            if adapter not in {"image_semantics", "rgbd_geometry"}:
                raise ValueError("workflow_modality_mismatch")
            with Image.open(item["file_path"]) as raw:
                raw.load()
                image = raw.convert("RGB")
                width, height = image.size
                grey = np.asarray(image.convert("L"), dtype=np.float32)
                quality = {"readable": True, "width": width, "height": height,
                    "mean_luma": float(grey.mean()), "dark_fraction": float((grey < 16).mean()),
                    "gradient_variance": float(np.diff(grey, axis=1).var()),
                    "gate_profile": "poc_decode_and_dimensions_only"}
                if min(width, height) < 32:
                    raise ValueError("image_dimensions_too_small")
                # Preserve native geometry for labels; only the preview is resized.
                image.save(folder / "image.png")
                image.thumbnail((640, 640))
                image.save(folder / "preview.jpg", quality=90)
            result.update(video_info=None, image_info=quality,
                conversion_info={"native_geometry_preserved": True, "training_format": "native_RGB_PNG",
                                 "preview_only_max_side": 640},
                alignment_info={"status": "not_applicable", "reason": "static_image_has_no_time_axis"},
                segmentation_info={"status": "not_applicable", "reason": "static_image_is_one_observation"},
                exported_media=(folder / "image.png").as_posix(), preview=(folder / "preview.jpg").as_posix())
        elif item["data_type"] == "video":
            if adapter != "video_wm":
                raise ValueError("workflow_modality_mismatch")
            probe = json.loads(run_checked(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_format", "-of", "json", item["file_path"]]))
            stream = probe["streams"][0]
            run_checked(["ffmpeg", "-v", "error", "-i", item["file_path"], "-map", "0:v:0", "-f", "null", "-"])
            duration = float(stream.get("duration", probe["format"].get("duration", 0)))
            if not math.isfinite(duration) or duration <= 0 or duration > 120:
                raise ValueError("poc_video_duration_out_of_scope")
            window = min(duration, float(parameters.get("clip_seconds", 4)))
            if not math.isfinite(window) or window <= 0:
                raise ValueError("invalid_model_window")
            frames = json.loads(run_checked(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", item["file_path"]]))["frames"]
            source_records = validate_frame_pts(frames, "source")
            source_pts = [row["source_pts_seconds"] for row in source_records]
            json_once(folder / "source_pts.json", source_pts)
            json_once(folder / "source_frame_pts.json", source_records)
            proxy = folder / "clip.mp4"
            run_checked(["ffmpeg", "-v", "error", "-y", "-i", item["file_path"], "-t", str(window),
                         "-an", "-vf", "scale=640:-2:force_original_aspect_ratio=decrease,fps=24", "-c:v", "libx264",
                         "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(proxy)])
            run_checked(["ffmpeg", "-v", "error", "-y", "-i", str(proxy), "-frames:v", "1", str(folder / "preview.jpg")])
            model_probe = json.loads(run_checked(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
                "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(proxy)]))["frames"]
            mapping = map_model_pts(frames, model_probe)
            json_once(folder / "frame_mapping.json", mapping)
            segment_id = "segment_" + digest({"episode": item["episode_id"], "start_ns": 0, "end_ns": round(window * 1e9), "fps": 24})
            result.update(video_info={"native_width": stream["width"], "native_height": stream["height"],
                "native_fps": stream.get("avg_frame_rate"), "native_duration": duration, "full_decode_passed": True,
                "source_pts_preserved": True, "native_frame_count": len(source_records),
                "source_pts_gate": "finite_strictly_increasing_no_missing", "model_fps": 24, "model_window_seconds": window},
                conversion_info={"format": "mp4_h264", "audio": "not_exported", "raw_preserved": True},
                alignment_info={"status": "single_video_pts_only", "rgb_action_sync": "not_provided"},
                segmentation_info={"status": "passed", "operator": "fixed_clip", "segment_id": segment_id,
                    "start_ns": 0, "end_ns": round(window * 1e9), "time_basis": "video_relative_pts", "hard_boundary_validation": "not_run"},
                exported_media=proxy.as_posix(), preview=(folder / "preview.jpg").as_posix())
        else:
            raise ValueError("unsupported_media_type")
        result.update(quality_status="passed", processing_info={"status": "passed", "operator_version": "0.1.0"})
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
        known_pts_errors = {prefix + suffix for prefix in ("source", "model")
                            for suffix in ("_pts_empty", "_pts_missing", "_pts_nonfinite", "_pts_nonmonotonic")}
        reason = str(error) if str(error) in known_pts_errors else "decode_or_conversion_failed"
        result.update(is_valid=False, quality_status="rejected", invalid_reason=[{"code": reason, "type": type(error).__name__}])
    return result


def align_source_modalities(items, assets, output, adapter):
    if adapter != "rgbd_geometry":
        return items
    pose_assets = [asset for asset in assets if asset["role"] == "pose"]
    depth_assets = [asset for asset in assets if asset["role"] == "depth"]
    if len(pose_assets) != 1:
        raise ValueError("rgbd_requires_one_explicit_pose_asset")
    pose_asset = pose_assets[0]
    from video2data.common.storage.local import local_path
    pose_rows = np.loadtxt(local_path(pose_asset["source_uri"]), ndmin=2)
    if pose_rows.shape[1] != 7 or not np.isfinite(pose_rows).all():
        raise ValueError("invalid_tartanair_pose_shape")
    for item in items:
        if not item["is_valid"]:
            continue
        meta = item["source_metadata"]
        frame_index = meta.get("frame_index")
        if not isinstance(frame_index, int) or not 0 <= frame_index < len(pose_rows):
            raise ValueError("rgbd_frame_to_pose_row_not_explicit")
        matches = [asset for asset in depth_assets if
            asset["source_metadata"].get("pair_key") == meta.get("pair_key") and
            asset["source_metadata"].get("camera_id") == meta.get("camera_id") and
            asset["source_metadata"].get("episode_key") == meta.get("episode_key")]
        if len(matches) != 1:
            raise ValueError("rgbd_depth_pair_missing_or_ambiguous")
        depth_asset = matches[0]
        with Image.open(local_path(depth_asset["source_uri"])) as image:
            rgba = np.asarray(image)
        if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError("packed_depth_must_be_four_uint8_channels")
        # Official TartanAir loader uses OpenCV's BGRA bytes reinterpreted as
        # little-endian float32. Pillow gives RGBA: restore BGRA byte order.
        bgra = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
        depth = bgra.view("<f4").reshape(rgba.shape[:2])
        if depth.shape != (item["image_info"]["height"], item["image_info"]["width"]):
            raise ValueError("rgb_depth_shape_mismatch")
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            raise ValueError("decoded_depth_has_no_valid_pixels")
        quaternion = pose_rows[frame_index, 3:7]
        if abs(float(np.linalg.norm(quaternion)) - 1) > .01:
            raise ValueError("source_pose_quaternion_not_unit")
        folder = Path(output) / item["sample_id"]
        np.savez_compressed(folder / "depth_pose.npz", depth_m=depth, valid_mask=valid,
            range_valid_mask=valid & (depth <= 200),
            source_pose_xyzw=pose_rows[frame_index], frame_index=np.array(frame_index, dtype=np.int64))
        item["modalities"] = ["rgb", "depth", "pose"]
        item["geometry_files"] = [f"media/{item['sample_id']}/depth_pose.npz"]
        item["alignment_info"] = {"status": "source_index_paired", "camera_id": meta["camera_id"],
            "frame_index": frame_index, "pair_key": meta["pair_key"], "time_sync_performed": False,
            "time_unit": "source_frame_index_not_ros_time", "depth_asset_id": depth_asset["asset_id"],
            "pose_asset_id": pose_asset["asset_id"], "pose_row_index": frame_index,
            "rgb_asset_id": item["source_asset_id"], "depth_unit": "meter_per_official_dataset",
            "pose_world_convention": "NED", "pose_transform_direction": "needs_authoritative_confirmation"}
        item["synchronization"] = "source_frame_index_paired_no_physical_clock_validation"
        item["coordinate_frames"] = {"status": "source_declared_not_transformed", "world": "NED",
            "pose_transform_direction": "needs_authoritative_confirmation"}
        item["geometry_info"] = {"valid_fraction": float(valid.mean()),
            "min_depth_m": float(depth[valid].min()), "max_depth_m": float(depth[valid].max()),
            "range_review_threshold_m": 200, "beyond_range_fraction": float((valid & (depth > 200)).mean()),
            "range_gate_note": "PoC远距复核阈值，不是传感器规格；原深度值完整保留，未静默截断",
            "decoder": "Pillow_RGBA_to_OpenCV_BGRA_then_little_endian_float32",
            "decoder_reference": "https://tartanair.org/modalities.html#raw-depth-image"}
        item["segmentation_info"] = {"status": "not_run", "reason": "native_frame_subset_not_a_model_training_window"}
    return items


def import_annotations(items, assets):
    annotations = [asset for asset in assets if asset["role"] in {"annotation", "caption"}]
    # Source-specific correspondence is mandatory; no global annotation is
    # silently attached to every image based on file proximity.
    for item in items:
        item["annotation_info"] = {"status": "not_run", "operator": "source_annotation_import",
            "available_annotation_assets": [a["asset_id"] for a in annotations],
            "reason": "source_specific_pairing_not_configured" if annotations else "no_source_annotation_provided",
            "vlm_called": False, "action_labels": "not_provided"}
        item["usage_eligibility"] = {"pipeline_review": "passed" if item["is_valid"] else "rejected",
            "video_wm": "blocked", "action_wma": "blocked"}
        item["training_eligible"] = False
    return items


def export_rows(items, published):
    root = Path(published)
    rows = []
    for item in sorted(items, key=lambda value: value["sample_id"]):
        row = {key: value for key, value in item.items() if key not in {"exported_media", "preview"}}
        for key in ("exported_media", "preview"):
            if key in item:
                row[key] = Path(item[key]).relative_to(root).as_posix()
        rows.append(row)
    return b"".join(canonical(row) + b"\n" for row in rows)


def verify_export(dataset_root):
    root = Path(dataset_root)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    for record in manifest["files"]:
        source = safe_child(root, record["path"])
        if source.stat().st_size != record["size"] or sha256(source) != record["sha256"]:
            raise ValueError("published_file_integrity_failed")
    rows = [json.loads(line) for line in (root / "samples.jsonl").read_text().splitlines()]
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate_export_sample_ids")
    if any(row["training_eligible"] for row in rows):
        raise ValueError("poc_must_not_claim_training_admission")
    for row in rows:
        if row["is_valid"]:
            media = safe_child(root, row["exported_media"])
            if media.suffix == ".png":
                with Image.open(media) as image:
                    image.load()
            elif media.suffix == ".mp4":
                run_checked(["ffmpeg", "-v", "error", "-i", str(media), "-f", "null", "-"])
    return {"passed": True, "sample_count": len(rows), "readable_samples": sum(row["is_valid"] for row in rows),
        "file_count": len(manifest["files"]), "training_eligible": False,
        "dataset_manifest_sha256": sha256(root / "dataset_manifest.json")}
