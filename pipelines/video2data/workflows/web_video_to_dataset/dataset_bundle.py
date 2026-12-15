"""端到端薄编排：现有清洗/发布 → WAM/VLA 派生 → 标准候选包导出。

只调用已有入口，不改变审核与训练准入语义。任何必要阶段失败、blocked 或
annotate.ok=false 都不输出声明 complete 的候选包；导出目录与处理 root 分离。
Managed profile 直接导出 training/reports/review，不运行旧的 WAM/VLA 派生。
"""
import json
from copy import deepcopy
from pathlib import Path

from video2data.common.io.video import validate_long_edge
from video2data.common.storage.local import digest, read_json, safe_child, sha256
from video2data.common.utils.timing import report as timing_report
from video2data.configs.run_config import validate_sequence_export_policy
from video2data.deploy.models.gpu_devices import DEFAULT_MIN_FREE_MEMORY_MB, validate_vipe_gpu_config
from video2data.tasks.alignment.camera_pose_estimate.geometry_quality import (
    check_geometry,
)
from video2data.tasks.conversion.dataset_export.candidate_bundle import (
    export_candidate_bundle,
)
from video2data.tasks.alignment.camera_pose_estimate.prediction_contract import (
    MANAGED_PROFILE,
    load_prediction,
    validate_artifact_mode_for_profile,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle import (
    export_sequence_dataset,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    SEQUENCE_EXPORT_RULES_VERSION,
)
from video2data.tasks.conversion.dataset_export.wam_dataset import build_wam_dataset
from video2data.tasks.evaluation.dataset_statistics.managed_reports import STAGE_ORDER
from video2data.tasks.processing.filter.media_quality_filter.scene_refinement import (
    effective_quality,
)
from video2data.tasks.segmentation.clip_policy import review_range_rejection
from video2data.tasks.segmentation.sequence_clips import split_sequence_clips
from video2data.workflows.web_video_to_dataset.workflow import Workflow


def required_stages_complete(verification):
    if not isinstance(verification, dict):
        return False
    if verification.get("cpu_processing_passed") is not True:
        return False
    if verification.get("blocked_stages"):
        return False
    if not (verification.get("model_verification") or {}).get("passed"):
        return False
    return True


def prepare_video_dataset_bundle(runtime_config, derivation_config, output_root):
    """运行必要阶段并导出本次运行产生的候选包；失败时不打包旧结果。"""
    processing_root = Path(runtime_config["root"]).resolve()
    candidate_root = Path(output_root).resolve()
    if (candidate_root == processing_root
            or candidate_root.is_relative_to(processing_root)
            or processing_root.is_relative_to(candidate_root)):
        raise ValueError("candidate_output_overlaps_processing_root")
    workflow = Workflow(runtime_config)
    try:
        verification = workflow.execute()
    except Exception as error:
        raise ValueError("workflow_execution_failed: " + type(error).__name__) from None
    if not required_stages_complete(verification):
        raise ValueError("workflow_required_stages_incomplete")
    publication_path = workflow.run / "publication.json"
    if not publication_path.is_file():
        raise ValueError("workflow_publication_missing")
    publication = read_json(publication_path)
    review_dir = Path(publication["published_path"])
    if not review_dir.is_dir():
        raise ValueError("workflow_publication_missing")
    build = build_wam_dataset(review_dir, dict(derivation_config, action="build"),
                              processing_root)
    if build.get("ok") is not True:
        raise ValueError("derivation_build_failed")
    derivation_id, derived_dir = build["derivation_id"], build["derived_dir"]
    model = (derivation_config.get("annotation") or {}).get("model")
    if isinstance(model, dict):
        annotate = build_wam_dataset(
            review_dir, dict(derivation_config, action="annotate",
                             derivation_id=derivation_id), processing_root)
        if annotate.get("ok") is not True:
            raise ValueError("derivation_annotation_failed")
        derivation_id, derived_dir = annotate["derivation_id"], annotate["derived_dir"]
    exported = export_candidate_bundle(review_dir, Path(derived_dir), output_root)
    return {"ok": True, "run_id": workflow.id,
            "dataset_version": publication["dataset_version"],
            "derivation_id": derivation_id,
            "candidate_bundle_dir": exported["bundle_dir"],
            "bundle_id": exported["bundle_id"],
            "training_release_created": False,
            "counts": exported["counts"], "missing": exported["missing"]}


def apply_managed_vipe_defaults(runtime_config):
    """Return a copy with the managed ViPE scaling and memory defaults applied.

    Accepts either the unified run config (``models.vipe``) or the compiled
    runtime config (``vipe``), so the resolved snapshot and the workflow see
    the same effective default.
    """
    config = deepcopy(runtime_config)
    models = config.get("models")
    section = models if isinstance(models, dict) else config
    vipe = section.get("vipe")
    if not isinstance(vipe, dict):
        vipe = section["vipe"] = {}
    vipe.setdefault("inference_long_edge", 512)
    vipe.setdefault("min_free_memory_mb", DEFAULT_MIN_FREE_MEMORY_MB)
    return config


def validate_managed_preflight(runtime_config):
    """Reject configurations the managed depth/state export cannot honor."""
    strategy = (runtime_config.get("parameters") or {}).get("segmentation_strategy")
    if strategy not in {"scene", "hybrid"}:
        raise ValueError("managed_profile_requires_scene_strategy")
    backend = (runtime_config.get("trajectory") or {}).get("backend", "vipe")
    if backend != "vipe":
        raise ValueError("managed_profile_requires_vipe_backend")
    vipe = runtime_config.get("vipe") or {}
    validate_artifact_mode_for_profile(MANAGED_PROFILE, vipe)
    if not vipe.get("python"):
        raise ValueError("managed_profile_requires_vipe_python")
    validate_vipe_gpu_config(vipe)
    validate_long_edge(vipe.get("inference_long_edge", 0))
    if runtime_config.get("gpu_enabled") is not True:
        raise ValueError("managed_profile_requires_gpu")
    return True


def managed_exit_code(result):
    """0 complete with sequences, 1 processing/empty, 2 contract failure."""
    if not isinstance(result, dict) or result.get("ok") is not True:
        return 2
    if result.get("processing_complete") is not True:
        return 1
    if result.get("sequence_available") is not True:
        return 1
    return 0


def _rows_from_run(run):
    results_path = run / "results.json"
    if results_path.is_file():
        return read_json(results_path)
    stages = run / "stages"
    if not stages.is_dir():
        return []
    candidates = sorted((path for path in stages.glob("*.json")
                         if not path.name.endswith(".state.json")),
                        key=lambda path: path.stat().st_mtime)
    for path in reversed(candidates):
        try:
            value = read_json(path).get("value")
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return value
    return []


def _run_state(run):
    path = run / "state.json"
    if not path.is_file():
        return {}
    try:
        return read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}


def _quality_metrics(quality):
    anomalies = quality.get("anomalies") or {}
    pts = quality.get("pts") or []
    return {"readable": quality.get("readable"),
            "frame_count": quality.get("frame_count"),
            "quality_status": quality.get("status"),
            "quality_reasons": list(quality.get("reasons") or []),
            "anomalies": anomalies,
            "raw_anomalies": quality.get("raw_anomalies"),
            "quality_refinement": quality.get("quality_refinement"),
            "hard_boundaries": len(quality.get("hard_boundaries") or []),
            "pts_range": ([float(pts[0]), float(pts[-1])] if pts else None)}


def _input_status(row, failed_stage=None, error_code=None):
    if row is None:
        return "failed", ["run_incomplete"], {}
    stages = {}
    for name in STAGE_ORDER:
        if name == "duplicates":
            continue
        value = row.get(name)
        if isinstance(value, dict) and value.get("execution"):
            stages[name] = {"execution": value["execution"],
                            "reason": value.get("reason")}
        else:
            stages[name] = {"execution": "not_executed",
                            "reason": "stage_not_in_run_snapshot"}
    if failed_stage in stages and stages[failed_stage]["execution"] == "not_executed":
        stages[failed_stage] = {"execution": "failed",
                                "reason": error_code or "stage_failed"}
    quality = row.get("quality") or {}
    register = row.get("register") or {}
    failed = [value.get("reason") or name for name, value in stages.items()
              if value["execution"] in {"failed", "blocked"}]
    quality_reasons = list(quality.get("reasons") or [])
    quality_status = quality.get("status")
    if register.get("execution") != "succeeded" or quality.get("readable") is False:
        status = "rejected"
        reasons = failed or quality_reasons or [register.get("reason")
                                                or quality.get("reason")
                                                or "unreadable_source"]
    elif failed:
        status, reasons = "failed", failed
    elif quality_status == "rejected":
        status, reasons = "rejected", quality_reasons or ["quality_rejected"]
    elif quality_status == "needs_review":
        status = "needs_review"
        reasons = ["quality_needs_review"] + sorted(
            name for name, spans in (quality.get("anomalies") or {}).items() if spans)
    else:
        status, reasons = "succeeded", []
    return status, [reason for reason in reasons if reason], stages


def _stage_aggregates(run, rows, failed_stage=None, error_code=None, vipe_results=None):
    stages = {}
    duplicates_path = run / "duplicates.json"
    if duplicates_path.is_file():
        duplicates = read_json(duplicates_path)
        pairs = duplicates.get("pairs") or duplicates.get("groups") or []
        stages["duplicates"] = {"execution": "succeeded",
                                "metrics": {"duplicate_pairs": len(pairs)},
                                "groups": duplicates}
    else:
        stages["duplicates"] = {"execution": "not_executed",
                                "reason": "duplicates_not_run"}
    for name in STAGE_ORDER:
        if name == "duplicates":
            continue
        values = [row.get(name) for row in rows if isinstance(row.get(name), dict)]
        executions = [value.get("execution") for value in values]
        if not executions and failed_stage == name:
            stages[name] = {"execution": "failed",
                            "reason": error_code or "stage_failed",
                            "metrics": {"inputs": 0, "succeeded": 0, "failed": 1}}
            continue
        if not executions:
            stages[name] = {"execution": "not_executed",
                            "reason": "stage_not_in_run_snapshot"}
            continue
        if all(execution == "succeeded" for execution in executions):
            execution, reason = "succeeded", None
        elif any(execution == "failed" for execution in executions):
            execution = "failed"
            reason = next((value.get("reason") for value in values
                           if value.get("execution") == "failed"), None)
        elif any(execution == "blocked" for execution in executions):
            execution = "blocked"
            reason = next((value.get("reason") for value in values
                           if value.get("execution") == "blocked"), None)
        else:
            execution, reason = "not_executed", "stage_not_executed"
        payload = {"execution": execution, "reason": reason,
                   "metrics": {"inputs": len(values),
                               "succeeded": sum(value == "succeeded"
                                                for value in executions),
                               "failed": sum(value in {"failed", "blocked"}
                                             for value in executions)}}
        if name in {"qwen", "semantic_gate"}:
            payload["results"] = [
                {"sample_id": row.get("sample_id"),
                 "results": (row.get(name) or {}).get("results") or []}
                for row in rows if isinstance(row.get(name), dict)]
        if name == "vipe" and vipe_results is not None:
            payload["results"] = vipe_results
        thresholds = next((value.get("thresholds") for value in values
                           if value.get("thresholds") is not None), None)
        if thresholds is not None:
            payload["thresholds"] = thresholds
        stages[name] = payload
    history_path = run / "stage_history.json"
    if history_path.is_file():
        history = read_json(history_path)
        publish = next((entry for entry in history if entry.get("stage") == "publish"),
                       None)
        if publish is not None:
            stages["publish"] = {"execution": publish.get("execution", "not_executed"),
                                 "reason": publish.get("reason")}
    return stages


def _evidence(run, rows):
    evidence = []
    for row in rows:
        video_id = (row.get("source") or {}).get("sha256")
        if not isinstance(video_id, str):
            continue
        segments = row.get("segments") or {}
        if segments.get("execution") == "succeeded" and segments.get("artifact_dir"):
            for segment in segments.get("segments") or []:
                media = segment.get("media")
                if not media:
                    continue
                start = segment.get("start_frame")
                end = segment.get("end_frame_exclusive")
                if (isinstance(start, int) and isinstance(end, int)
                        and review_range_rejection(start, end)):
                    continue
                try:
                    path = safe_child(run, Path(segments["artifact_dir"]) / media)
                except ValueError:
                    continue
                if path.is_file():
                    evidence.append({
                        "video_id": video_id,
                        "range_id": segment.get("analysis_window_id")
                        or segment.get("segment_id"),
                        "kind": "preview", "source_path": str(path),
                        "source_frame_range": [segment.get("start_frame"),
                                               segment.get("end_frame_exclusive")],
                        "stage": "segments"})
        analysis = row.get("analysis") or {}
        if analysis.get("execution") == "succeeded" and analysis.get("artifact_dir"):
            for candidate in analysis.get("scene_candidates") or []:
                frame = candidate.get("frame")
                for image in candidate.get("evidence_images") or []:
                    try:
                        path = safe_child(run, Path(analysis["artifact_dir"])
                                          / image["path"])
                    except (ValueError, KeyError):
                        continue
                    if path.is_file():
                        evidence.append({
                            "video_id": video_id,
                            "range_id": f"analysis_{frame}",
                            "kind": "frame",
                            "filename": Path(image["path"]).name,
                            "source_path": str(path), "stage": "analysis"})
    return evidence


def _shot_geometry(row, source, prediction, window_id):
    intrinsics = prediction.get("intrinsics")
    if intrinsics is None:
        return {"status": "needs_review", "reason": "intrinsics_unavailable",
                "domains": [], "checks": {}}
    intrinsics = list(intrinsics)
    camera_to_world = list(prediction["camera_to_world"])
    pose_rows = []
    for index, matrix in enumerate(camera_to_world):
        values = intrinsics[index]
        pose_rows.append({
            "source_frame_index": int(prediction["source_frame_indices"][index]),
            "source_pts_seconds": float(prediction["timestamps"][index]),
            "c2w": [list(row_values) for row_values in matrix],
            "intrinsics": [float(values[0][0]), float(values[1][1]),
                           float(values[0][2]), float(values[1][2])]})
    quality = row.get("quality") or {}
    stream = quality.get("stream") or {}
    media = {"video_path": None,
             "video_sha256": source.get("sha256"),
             "image_size": ({"width": int(stream["width"]),
                             "height": int(stream["height"])}
                            if stream.get("width") and stream.get("height") else None),
             "intrinsics_units": "pixels",
             "source_reference": {"sample_id": row.get("sample_id"),
                                  "source_sha256": source.get("sha256")}}
    trajectory = {"execution": "succeeded", "shots": [{
        "window_id": window_id, "rows": pose_rows, "intrinsics_units": "pixels",
        "camera_axes": "OpenCV_right_down_forward", "pose_format": "c2w_4x4",
        "origin": "vipe_estimated", "backend": "vipe",
        "scale": prediction["scale_status"]}]}
    return check_geometry(trajectory, quality.get("pts") or [],
                          (row.get("analysis") or {}).get("windows") or [],
                          media, {"epipolar": {"enabled": False}})


def _elapsed_seconds(run):
    path = run / "timing/spans.jsonl"
    if not path.is_file():
        return None
    try:
        records = timing_report(path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    roots = [row["seconds"] for row in records.get("records", [])
             if row.get("kind") == "run" and isinstance(row.get("seconds"), (int, float))]
    return max(roots) if roots else None


def managed_run_snapshot(workflow, verification, policy):
    """Build a snapshot from this run's verified receipts; never import old results."""
    run = Path(workflow.run)
    rules_version = SEQUENCE_EXPORT_RULES_VERSION
    rows = _rows_from_run(run)
    state = _run_state(run)
    failed_stage = state.get("failed_stage")
    error_code = state.get("error_code")
    by_sample = {row.get("sample_id"): row for row in rows}
    sources = [dict(source) for source in workflow.config.get("inputs") or []]
    for source in sources:
        source.setdefault("aliases", [source.get("path")])
    inputs = []
    for source in sources:
        row = by_sample.get(source.get("sample_id"))
        quality = (row or {}).get("quality") or {}
        effective = effective_quality(quality, (row or {}).get("analysis") or {})
        view_row = dict(row) if isinstance(row, dict) else row
        if isinstance(view_row, dict):
            view_row["quality"] = effective
        status, reasons, stages = _input_status(view_row, failed_stage, error_code)
        inputs.append({"sample_id": source.get("sample_id"),
                       "source": {"sha256": source.get("sha256"),
                                  "origin_name": source.get("origin_name")
                                  or Path(source.get("path", "")).name,
                                  "kind": source.get("kind") or "unknown"},
                       "status": status, "reasons": reasons,
                       "stages": stages,
                       "metrics": _quality_metrics(effective)})
    clips, evidence, geometry_rejections = [], _evidence(run, rows), []
    vipe_results, segment_rejections = [], []
    seen_segment_rejections = set()

    def reject_segment(sample_id, analysis_window_id, start, end, reason):
        key = (sample_id, analysis_window_id, start, end, reason)
        if key in seen_segment_rejections:
            return
        seen_segment_rejections.add(key)
        segment_rejections.append({
            "sample_id": sample_id, "analysis_window_id": analysis_window_id,
            "start_frame": start, "end_frame_exclusive": end, "reason": reason})

    for row in rows:
        row_segments = row.get("segments") or {}
        for item in row_segments.get("skipped_ranges") or []:
            if isinstance(item, dict):
                reject_segment(row.get("sample_id"), item.get("analysis_window_id"),
                               item.get("start_frame"), item.get("end_frame_exclusive"),
                               item.get("reason") or "too_short")
        for segment in row_segments.get("segments") or []:
            if not isinstance(segment, dict):
                continue
            start = segment.get("start_frame")
            end = segment.get("end_frame_exclusive")
            if isinstance(start, int) and isinstance(end, int):
                reason = review_range_rejection(start, end)
                if reason:
                    reject_segment(row.get("sample_id"),
                                   segment.get("analysis_window_id"),
                                   start, end, reason)
        vipe = row.get("vipe") or {}
        if not vipe.get("artifact_dir"):
            continue
        source = row.get("source") or {}
        source_row = next((item for item in sources
                           if item.get("sample_id") == row.get("sample_id")), {})
        sample = {"sample_id": row.get("sample_id"),
                  "source": {"sha256": source.get("sha256"),
                             "path": source.get("path"),
                             "aliases": source_row.get("aliases") or [source.get("path")]},
                  "quality": row.get("quality") or {},
                  "analysis": row.get("analysis") or {}}
        shot_records, predictions = [], {}
        for shot_result in vipe.get("shots") or []:
            relative = shot_result.get("prediction_manifest")
            window_id = shot_result.get("analysis_window_id")
            result = {"sample_id": row.get("sample_id"),
                      "analysis_window_id": window_id or shot_result.get("segment_id"),
                      "execution": shot_result.get("execution") or "not_executed",
                      "reason": shot_result.get("reason")}
            if shot_result.get("execution") != "succeeded":
                vipe_results.append(result)
                continue
            if not isinstance(relative, str) or not window_id:
                result["reason"] = "prediction_manifest_missing"
                vipe_results.append(result)
                continue
            try:
                manifest_path = safe_child(run, Path(vipe["artifact_dir"]) / relative)
            except ValueError:
                result["reason"] = "prediction_manifest_missing"
                vipe_results.append(result)
                continue
            if not manifest_path.is_file():
                result["reason"] = "prediction_manifest_missing"
                vipe_results.append(result)
                continue
            if sha256(manifest_path) != shot_result.get("prediction_manifest_sha256"):
                result["reason"] = "prediction_manifest_hash_mismatch"
                vipe_results.append(result)
                continue
            prediction = load_prediction(manifest_path)
            geometry = _shot_geometry(row, source, prediction, window_id)
            if geometry.get("status") == "rejected":
                result["reason"] = geometry.get("missing") or "geometry_rejected"
                vipe_results.append(result)
                geometry_rejections.append({
                    "sample_id": row.get("sample_id"),
                    "analysis_window_id": window_id,
                    "reason": geometry.get("missing") or "geometry_rejected",
                    "checks": geometry.get("checks")})
                continue
            vipe_results.append(result)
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
        shot_by_window = {shot["analysis_window_id"]: shot for shot in shot_records}
        for clip in split_sequence_clips(sample, {"shots": shot_records}, policy):
            source_start, source_end = clip["source_frame_range"]
            rejection = review_range_rejection(source_start, source_end)
            if rejection:
                reject_segment(row.get("sample_id"), clip.get("analysis_window_id"),
                               source_start, source_end, rejection)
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
    verification_ok = False
    if isinstance(verification, dict):
        verification_ok = bool(
            verification.get("cpu_processing_passed") is True
            and not verification.get("blocked_stages")
            and (verification.get("model_verification") or {}).get("passed") is True)
    statuses = [row["status"] for row in inputs]
    processing_complete = bool(
        verification_ok and not geometry_rejections
        and all(status in {"succeeded", "needs_review"} for status in statuses))
    models = {"trajectory_backend": (workflow.config.get("trajectory") or {}).get(
        "backend", "vipe")}
    vipe_config = workflow.config.get("vipe") or {}
    weights_manifest = vipe_config.get("weights_manifest")
    weights_sha = (sha256(weights_manifest)
                   if isinstance(weights_manifest, str)
                   and Path(weights_manifest).is_file() else None)
    models["vipe"] = {"commit": vipe_config.get("commit"),
                      "artifact_mode": vipe_config.get("artifact_mode", "pose_only"),
                      "weights_manifest_sha256": weights_sha}
    source_stages, source_rejections = {}, {}
    for entry in inputs:
        sha = (entry.get("source") or {}).get("sha256")
        if not isinstance(sha, str):
            continue
        source_stages[sha] = {
            name: {"execution": value.get("execution"),
                   "reason": value.get("reason")}
            for name, value in (entry.get("stages") or {}).items()
            if isinstance(value, dict)}
        source_rejections[sha] = list(entry.get("reasons") or [])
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
        "reports": {"run_id": workflow.id,
                    "elapsed_seconds": _elapsed_seconds(run),
                    "inputs": inputs,
                    "stages": _stage_aggregates(run, rows, failed_stage, error_code,
                                                vipe_results),
                    "source_stages": source_stages,
                    "source_rejections": source_rejections,
                    "sampling": {}, "evidence": evidence,
                    "segment_rejections": segment_rejections,
                    "geometry_rejections": geometry_rejections},
    }


def prepare_managed_dataset(runtime_config, export_config, output_root,
                            review_resources, run_id=None):
    """Run the current workflow and export the managed package from its own receipts."""
    export_config = validate_sequence_export_policy(export_config)
    runtime_config = apply_managed_vipe_defaults(runtime_config)
    vipe = runtime_config["vipe"]
    vipe["inference_long_edge"] = validate_long_edge(vipe["inference_long_edge"])
    validate_managed_preflight(runtime_config)
    processing_root = Path(runtime_config["root"]).resolve()
    output_root = Path(output_root).resolve()
    if (output_root == processing_root
            or output_root.is_relative_to(processing_root)
            or processing_root.is_relative_to(output_root)):
        raise ValueError("managed_output_overlaps_processing_root")
    workflow = Workflow(runtime_config, run_id)
    failure = None
    try:
        verification = workflow.execute()
    except Exception as error:
        verification = None
        failure = type(error).__name__
    snapshot = managed_run_snapshot(workflow, verification, export_config or {})
    result = export_sequence_dataset(snapshot, output_root, export_config or {},
                                     review_resources)
    if failure:
        result["processing_error"] = failure
    return result
