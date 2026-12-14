"""Independent verification for a managed dataset package.

Checks two inventories, array contracts and report/evidence references without
importing models. Appending review decisions never invalidates the frozen
inventory because decisions and the runtime lock are excluded by contract.
"""
import json
from pathlib import Path

import numpy as np

from video2data.common.storage.local import check_files, read_json, safe_child, sha256
from video2data.tasks.conversion.dataset_export.managed_bundle_contract import (
    MANAGED_SCHEMA_VERSION,
    validate_managed_manifest,
    validate_training_manifest,
)
from video2data.tasks.conversion.dataset_export.phase1_contract import (
    LEGACY_MANAGED_PROFILE,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    SEQUENCE_BUNDLE_SCHEMA_VERSION,
)
from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
    verify_sequence_dataset,
)


def _verify_samples(clip, samples, errors, trajectory_timestamps=None):
    clip_id = clip["clip_id"]
    required = {"sample_ids", "frame_indices", "timestamps", "state_goal"}
    if set(samples.files) != required:
        errors.append(f"{clip_id}: samples_keys")
        return 0
    count = len(samples["frame_indices"])
    frame_indices = samples["frame_indices"]
    if frame_indices.dtype != np.int64 or frame_indices.shape != (count, 9):
        errors.append(f"{clip_id}: frame_indices_contract")
    elif np.any(frame_indices < 0) or np.any(frame_indices >= clip["frames"]):
        errors.append(f"{clip_id}: frame_indices_out_of_range")
    elif np.any(np.diff(frame_indices, axis=1) <= 0):
        errors.append(f"{clip_id}: frame_indices_not_unique_or_ordered")
    if samples["timestamps"].shape != (count, 9) or samples["timestamps"].dtype != np.float64:
        errors.append(f"{clip_id}: sample_timestamps_contract")
    elif not np.isfinite(samples["timestamps"]).all():
        errors.append(f"{clip_id}: sample_timestamps_nonfinite")
    elif trajectory_timestamps is not None:
        expected = trajectory_timestamps[frame_indices]
        if not np.allclose(samples["timestamps"], expected, atol=1e-9):
            errors.append(f"{clip_id}: sample_timestamps_mismatch")
    if samples["state_goal"].shape != (count, 25) or samples["state_goal"].dtype != np.float32:
        errors.append(f"{clip_id}: state_goal_contract")
    elif not np.isfinite(samples["state_goal"]).all():
        errors.append(f"{clip_id}: state_goal_nonfinite")
    identifiers = [str(value) for value in samples["sample_ids"].tolist()]
    if samples["sample_ids"].dtype.kind != "U" or len(identifiers) != count:
        errors.append(f"{clip_id}: sample_ids_contract")
    elif len(set(identifiers)) != count:
        errors.append(f"{clip_id}: sample_ids_duplicate")
    if count != clip["windows"]:
        errors.append(f"{clip_id}: window_count_mismatch")
    return count


def _verify_trajectory(clip, trajectory, errors):
    clip_id = clip["clip_id"]
    count = clip["frames"]
    if (trajectory["camera_to_world"].dtype != np.float32
            or trajectory["camera_to_world"].shape != (count, 4, 4)):
        errors.append(f"{clip_id}: camera_to_world_contract")
    elif not np.isfinite(trajectory["camera_to_world"]).all():
        errors.append(f"{clip_id}: camera_to_world_nonfinite")
    if trajectory["timestamps"].dtype != np.float64 or trajectory["timestamps"].shape != (count,):
        errors.append(f"{clip_id}: trajectory_timestamps_contract")
    elif (not np.isfinite(trajectory["timestamps"]).all()
          or np.any(np.diff(trajectory["timestamps"]) <= 0)):
        errors.append(f"{clip_id}: trajectory_timestamps_not_increasing")
    if (trajectory["source_frame_indices"].dtype != np.int64
            or trajectory["source_frame_indices"].shape != (count,)):
        errors.append(f"{clip_id}: source_frame_indices_contract")
    elif np.any(np.diff(trajectory["source_frame_indices"]) != 1):
        errors.append(f"{clip_id}: source_frame_indices_not_continuous")
    else:
        start, end = clip.get("source_frame_range") or [None, None]
        indices = trajectory["source_frame_indices"]
        if (start is not None and end is not None
                and (int(indices[0]) != start or int(indices[-1]) + 1 != end)):
            errors.append(f"{clip_id}: source_frame_indices_range_mismatch")
    if "intrinsics" in trajectory.files:
        intrinsics = trajectory["intrinsics"]
        if intrinsics.dtype != np.float32 or intrinsics.shape != (count, 3, 3):
            errors.append(f"{clip_id}: intrinsics_contract")
        elif not np.isfinite(intrinsics).all():
            errors.append(f"{clip_id}: intrinsics_nonfinite")


def _verify_arrays(training_root, training, errors, counts):
    total_samples = total_frames = 0
    for clip in training["clips"]:
        clip_id = clip["clip_id"]
        files = clip["files"]
        start, end = clip.get("source_frame_range") or [None, None]
        if start is None or end is None or end - start != clip["frames"]:
            errors.append(f"{clip_id}: source_frame_range_mismatch")
        try:
            depth = np.load(safe_child(training_root, files["depth"]), mmap_mode="r")
            if depth.dtype != np.float32 or depth.shape != (clip["frames"], 96, 160):
                errors.append(f"{clip_id}: depth_shape_or_dtype")
            else:
                for offset in range(0, clip["frames"], 32):
                    block = np.asarray(depth[offset:offset + 32])
                    if np.isinf(block).any():
                        errors.append(f"{clip_id}: depth_nonfinite")
                        break
                    finite = np.isfinite(block)
                    if finite.any():
                        values = block[finite]
                        if float(values.min()) < 0.0 or float(values.max()) > 1.0:
                            errors.append(f"{clip_id}: depth_out_of_range")
                            break
            with np.load(safe_child(training_root, files["trajectory"]),
                         allow_pickle=False) as trajectory:
                _verify_trajectory(clip, trajectory, errors)
                trajectory_timestamps = np.asarray(trajectory["timestamps"])
                total_frames += len(trajectory_timestamps)
            with np.load(safe_child(training_root, files["samples"]),
                         allow_pickle=False) as samples:
                total_samples += _verify_samples(clip, samples, errors,
                                                 trajectory_timestamps)
            if files.get("color"):
                color = np.load(safe_child(training_root, files["color"]), mmap_mode="r")
                if color.dtype != np.uint8 or color.shape != (clip["frames"], 96, 160, 3):
                    errors.append(f"{clip_id}: color_contract")
        except (OSError, ValueError, KeyError) as error:
            errors.append(f"{clip_id}: {error}")
    counts.update({"clips": len(training["clips"]), "samples": total_samples,
                   "frames": total_frames})
    expected = training["counts"]
    if expected.get("clips") != len(training["clips"]):
        errors.append("training_counts_clips_mismatch")
    if expected.get("samples") != total_samples:
        errors.append("training_counts_samples_mismatch")
    if expected.get("videos") != len(training["sources"]):
        errors.append("training_counts_videos_mismatch")


def _verify_reports(bundle_dir, manifest, training, errors):
    if manifest.get("artifact_complete") is not True:
        errors.append("artifact_complete_false")
    if (manifest["training"].get("clips") != training["counts"].get("clips")
            or manifest["training"].get("samples") != training["counts"].get("samples")):
        errors.append("root_training_counts_mismatch")
    if (manifest["counts"].get("clips") != training["counts"].get("clips")
            or manifest["counts"].get("samples") != training["counts"].get("samples")):
        errors.append("root_counts_mismatch")
    try:
        summary = read_json(safe_child(bundle_dir, manifest["reports"]["summary"]))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        errors.append("summary_unreadable: " + str(error))
        return
    if summary.get("dataset_id") != training["dataset_id"]:
        errors.append("summary_dataset_id_mismatch")
    window = summary.get("window_counts") or {}
    if (window.get("clips") != training["counts"].get("clips")
            or window.get("samples") != training["counts"].get("samples")):
        errors.append("summary_window_counts_mismatch")
    for relative in manifest["reports"]["stages"]:
        try:
            payload = read_json(safe_child(bundle_dir, relative))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append("stage_report_unreadable: " + str(error))
            continue
        if "execution" not in payload:
            errors.append("stage_report_missing_execution: " + relative)
        listed = {row["path"] for row in manifest["files"]}
        for evidence in payload.get("evidence") or []:
            path = evidence.get("path", "")
            if not isinstance(path, str) or not path.startswith("reports/evidence/"):
                errors.append("evidence_path_invalid: " + relative)
                continue
            if path not in listed:
                errors.append("evidence_not_in_inventory: " + path)
                continue
            try:
                safe_child(bundle_dir, path)
            except ValueError:
                errors.append("evidence_path_unsafe: " + path)


def _verify_completeness(bundle_dir, manifest, training, errors):
    allowed = {"manifest.json", "training/dataset.json",
               "review/decisions.jsonl", "review/.review.lock"}
    allowed.update(row["path"] for row in manifest["files"])
    allowed.update("training/" + row["path"] for row in training["files"])
    for path in bundle_dir.rglob("*"):
        if path.is_symlink():
            errors.append("symlink_not_allowed: "
                          + path.relative_to(bundle_dir).as_posix())
            continue
        if not path.is_file():
            continue
        relative = path.relative_to(bundle_dir).as_posix()
        if relative not in allowed:
            errors.append("unlisted_file: " + relative)


def verify_managed_dataset(bundle_dir):
    """Route by root schema; old bundles keep their original return fields."""
    bundle_dir = Path(bundle_dir)
    errors = []
    counts = {}
    try:
        manifest = read_json(bundle_dir / "manifest.json")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return {"passed": False, "artifact_integrity_passed": False,
                "processing_complete": False,
                "training_candidate_available": False,
                "errors": [str(error)], "counts": {}}
    schema = manifest.get("schema_version") if isinstance(manifest, dict) else None
    if schema == SEQUENCE_BUNDLE_SCHEMA_VERSION:
        return verify_sequence_dataset(bundle_dir)
    if schema not in {MANAGED_SCHEMA_VERSION, LEGACY_MANAGED_PROFILE}:
        return {"passed": False, "artifact_integrity_passed": False,
                "processing_complete": False,
                "training_candidate_available": False,
                "errors": ["unknown_manifest_schema"], "counts": {}}
    try:
        validate_managed_manifest(manifest)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return {"passed": False, "artifact_integrity_passed": False,
                "processing_complete": False,
                "training_candidate_available": False,
                "errors": [str(error)], "counts": {}}
    try:
        check_files(bundle_dir, manifest["files"])
    except (OSError, ValueError) as error:
        errors.append("root_inventory: " + str(error))
    training = None
    try:
        training_path = safe_child(bundle_dir, manifest["training"]["manifest"])
        if sha256(training_path) != manifest["training"]["manifest_sha256"]:
            errors.append("training_manifest_digest_mismatch")
        training = read_json(training_path)
        validate_training_manifest(training)
        if training["dataset_id"] != manifest["dataset_id"]:
            errors.append("dataset_id_mismatch")
        check_files(bundle_dir / "training", training["files"])
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        errors.append("training_manifest: " + str(error))
    if training is not None:
        _verify_arrays(bundle_dir / "training", training, errors, counts)
        _verify_reports(bundle_dir, manifest, training, errors)
        _verify_completeness(bundle_dir, manifest, training, errors)
    decisions = bundle_dir / "review/decisions.jsonl"
    if decisions.is_symlink():
        errors.append("symlink_not_allowed: review/decisions.jsonl")
    elif decisions.exists():
        try:
            for line in decisions.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    json.loads(line)
        except (OSError, json.JSONDecodeError) as error:
            errors.append("decisions_corrupt: " + str(error))
    integrity = not errors
    return {"passed": integrity, "artifact_integrity_passed": integrity,
            "processing_complete": bool(manifest.get("processing_complete")),
            "training_candidate_available": bool(
                manifest.get("training_candidate_available")),
            "errors": errors, "counts": counts}
