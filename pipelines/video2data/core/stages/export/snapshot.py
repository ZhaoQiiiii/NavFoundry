"""Build a sequence export snapshot from one run's own receipts and predictions.

This module only reads run data and prediction artifacts. It never starts
ViPE, imports Workflow, or borrows results from an old published package.
"""
from pathlib import Path

from video2data.core.shared.storage.local import digest, safe_child, sha256
from video2data.core.shared.contracts.sequence_bundle import (
    SEQUENCE_EXPORT_RULES_VERSION,
)
from video2data.core.shared.contracts.geometry_quality import shot_geometry
from video2data.core.shared.contracts.prediction_contract import load_prediction
from video2data.core.shared.contracts.scene_refinement import effective_quality
from video2data.core.shared.contracts.video_stages import VIDEO_ORDER
from video2data.core.stages.export.sequence_clips import split_sequence_clips
from video2data.core.shared.run_state import load_run_rows, load_run_state


def sequence_verification_complete(verification):
    """True only when a verification receipt supports a complete export."""
    if not isinstance(verification, dict):
        return False
    if verification.get("cpu_processing_passed") is not True:
        return False
    if verification.get("blocked_stages") \
            or verification.get("failed_stages"):
        return False
    if (verification.get("model_verification") or {}).get("passed") is not True:
        return False
    if verification.get("errors"):
        return False
    if "passed" in verification and verification.get("passed") is not True:
        return False
    return True


def input_status(row, failed_stage=None, error_code=None):
    """Return the input status needed to decide processing completeness."""
    if row is None:
        return "failed"
    stages = {}
    for name in VIDEO_ORDER:
        value = row.get(name)
        if isinstance(value, dict) and value.get("execution"):
            stages[name] = {"execution": value["execution"],
                            "reason": value.get("reason")}
        else:
            stages[name] = {"execution": "not_executed",
                            "reason": "stage_not_in_run_snapshot"}
    if failed_stage in stages \
            and stages[failed_stage]["execution"] == "not_executed":
        stages[failed_stage] = {"execution": "failed",
                                "reason": error_code or "stage_failed"}
    quality = row.get("quality") or {}
    register = row.get("register") or {}
    quality_status = quality.get("status")
    failed = [value.get("reason") or name for name, value in stages.items()
              if value["execution"] in {"failed", "blocked"}]
    if register.get("execution") != "succeeded" \
            or quality.get("readable") is False:
        return "rejected"
    if failed:
        return "failed"
    if quality_status == "rejected":
        return "rejected"
    if quality_status == "needs_review":
        return "needs_review"
    return "succeeded"


def managed_run_snapshot(workflow, verification, policy, *, rows=None,
                         sources=None):
    """Build a snapshot from this run's verified receipts; never import old results."""
    run = Path(workflow.run)
    rules_version = SEQUENCE_EXPORT_RULES_VERSION
    if rows is None:
        rows = load_run_rows(run)
    else:
        rows = list(rows)
    for row in rows:
        for legacy in ("qwen", "source_pose"):
            if legacy in row:
                raise ValueError("legacy_stage_key_removed: " + legacy)
    state = load_run_state(run)
    failed_stage = state.get("failed_stage")
    error_code = state.get("error_code")
    by_sample = {row.get("sample_id"): row for row in rows}
    if sources is None:
        sources = [dict(source)
                   for source in workflow.config.get("inputs") or []]
    else:
        sources = [dict(source) for source in sources]
    for source in sources:
        source.setdefault("aliases", [source.get("path")])
    statuses = []
    for source in sources:
        row = by_sample.get(source.get("sample_id"))
        quality = (row or {}).get("quality") or {}
        effective = effective_quality(quality, (row or {}).get("analysis") or {})
        view_row = dict(row) if isinstance(row, dict) else row
        if isinstance(view_row, dict):
            view_row["quality"] = effective
        statuses.append(input_status(view_row, failed_stage, error_code))

    clips, geometry_rejected = [], False

    for row in rows:
        vipe = row.get("vipe") or {}
        if not vipe.get("artifact_dir"):
            continue
        source = row.get("source") or {}
        source_row = next((item for item in sources
                           if item.get("sample_id") == row.get("sample_id")), {})
        sample = {"sample_id": row.get("sample_id"),
                  "source": {"sha256": source.get("sha256"),
                             "path": source.get("path"),
                             "aliases": source_row.get("aliases")
                             or [source.get("path")]},
                  "quality": row.get("quality") or {},
                  "analysis": row.get("analysis") or {}}
        shot_records, predictions = [], {}
        for shot_result in vipe.get("shots") or []:
            relative = shot_result.get("prediction_manifest")
            window_id = shot_result.get("analysis_window_id")
            if shot_result.get("execution") != "succeeded":
                continue
            if not isinstance(relative, str) or not window_id:
                continue
            try:
                manifest_path = safe_child(
                    run, Path(vipe["artifact_dir"]) / relative)
            except ValueError:
                continue
            if not manifest_path.is_file():
                continue
            if sha256(manifest_path) \
                    != shot_result.get("prediction_manifest_sha256"):
                continue
            prediction = load_prediction(manifest_path)
            geometry = shot_geometry(row, source, prediction, window_id)
            if geometry.get("status") == "rejected":
                geometry_rejected = True
                continue
            shot_records.append({
                "analysis_window_id": window_id,
                "coordinate_domain": "domain_" + digest(
                    [source.get("sha256"), window_id, "vipe_depth_pose"])[:16],
                "start_frame": shot_result.get("start_frame"),
                "end_frame_exclusive": shot_result.get("end_frame_exclusive"),
                "timestamps": prediction["timestamps"],
                "source_frame_indices": prediction["source_frame_indices"],
                "camera_to_world": prediction["camera_to_world"],
                "intrinsics": prediction.get("intrinsics"),
                "scale_status": prediction["scale_status"],
                "geometry_status": geometry.get("status"),
                "geometry_reason": geometry.get("reason"),
                "image_geometry": prediction.get("image_geometry"),
                "execution": "succeeded"})
            predictions[window_id] = prediction
        shot_by_window = {shot["analysis_window_id"]: shot
                          for shot in shot_records}
        for clip in split_sequence_clips(sample, {"shots": shot_records}, policy):
            source_start, source_end = clip["source_frame_range"]
            if review_range_rejection(source_start, source_end):
                continue
            prediction = predictions.get(clip["analysis_window_id"])
            shot = shot_by_window.get(clip["analysis_window_id"])
            if prediction is None or shot is None:
                continue
            start, end = clip["row_range"]
            clip["depth"] = prediction["depth"][start:end]
            clip["valid"] = prediction["valid"][start:end]
            clip["geometry_status"] = shot.get("geometry_status")
            clip["geometry_reason"] = shot.get("geometry_reason")
            clip["image_geometry"] = shot.get("image_geometry")
            clips.append(clip)
    verification_ok = sequence_verification_complete(verification)
    processing_complete = bool(
        verification_ok and not geometry_rejected
        and all(status in {"succeeded", "needs_review"} for status in statuses))
    models = {"trajectory_backend": "vipe"}
    vipe_config = workflow.config.get("vipe") or {}
    weights_manifest = vipe_config.get("weights_manifest")
    weights_sha = (sha256(weights_manifest)
                   if isinstance(weights_manifest, str)
                   and Path(weights_manifest).is_file() else None)
    models["vipe"] = {"commit": vipe_config.get("commit"),
                      "artifact_mode": vipe_config.get("artifact_mode", "pose_only"),
                      "weights_manifest_sha256": weights_sha}
    return {
        "batch": {"batch_id": workflow.id,
                  "inputs_sha256": digest(workflow.config.get("inputs") or []),
                  "code_sha256": workflow.code_hash,
                  "export_rules_version": rules_version,
                  "models": models,
                  "failure_state": "none" if processing_complete else "partial"},
        "sources": sources,
        "clips": clips,
        "processing_complete": processing_complete,
        "sequence_available": bool(clips),
    }


def review_range_rejection(start_frame, end_frame_exclusive):
    """Return why a review/training range must be skipped, or None if usable."""
    if end_frame_exclusive - start_frame < 2:
        return "too_short"
    return None
