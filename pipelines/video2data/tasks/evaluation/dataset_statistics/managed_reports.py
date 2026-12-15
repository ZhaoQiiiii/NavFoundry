"""Managed stage reports and package-relative review evidence.

Reports cover every input, including rejected and failed ones, and never turn a
stage that was not executed into a success. Evidence is copied once per source
identity/range; review reads those relative paths instead of the working tree.
No arrays, credentials or absolute working paths enter the reports.
"""
from collections import Counter

from video2data.tasks.evaluation.dataset_statistics.report_common import (
    REPORTS_SCHEMA_VERSION,
    SAFE_NAME,
    SECRET_KEYS,
    copy_evidence as _copy_evidence,
    input_stage as _input_stage,
    redact as _redact,
    safe_name as _safe_name,
    sanitize as _sanitize,
    stage_report as _stage_report,
    video_id as _video_id,
)

STAGE_ORDER = ("register", "quality", "duplicates", "analysis", "source_pose",
               "vipe", "qwen", "semantic_gate", "segments", "publish")
DERIVED_STAGES = ("geometry", "sampling")


def input_views(snapshot):
    """Per-input status, quality and review questions shared by both formats."""
    inputs, quality, questions = [], [], []
    for row in snapshot.get("inputs") or []:
        sample_id = row.get("sample_id")
        status = row.get("status") or "unknown"
        reasons = list(row.get("reasons") or [])
        inputs.append({"sample_id": sample_id,
                       "video_id": (row.get("source") or {}).get("sha256"),
                       "status": status, "reasons": _sanitize(reasons),
                       "stages": {name: _input_stage(row, name)[0]
                                  for name in STAGE_ORDER}})
        metrics = row.get("metrics") or {}
        quality.append({"sample_id": sample_id,
                        "readable": metrics.get("readable"),
                        "frame_count": metrics.get("frame_count"),
                        "quality_status": metrics.get("quality_status"),
                        "quality_reasons": _sanitize(metrics.get("quality_reasons")),
                        "hard_boundaries": metrics.get("hard_boundaries"),
                        "anomalies": _sanitize(metrics.get("anomalies")),
                        "raw_anomalies": _sanitize(metrics.get("raw_anomalies")),
                        "quality_refinement": _sanitize(
                            _redact(metrics.get("quality_refinement"))),
                        "reason": None if metrics else "quality_metrics_not_reported"})
        questions.extend(f"{sample_id}: {reason}" for reason in reasons)
    return inputs, quality, questions


def input_counts(inputs):
    statuses = Counter(row["status"] for row in inputs)
    return {"total": len(inputs), "succeeded": statuses["succeeded"],
            "needs_review": statuses["needs_review"],
            "rejected": statuses["rejected"],
            "failed": statuses["failed"],
            "blocked": statuses["blocked"],
            "unknown": statuses["unknown"]}


def sequence_geometry_report(sequence_index, snapshot):
    """Geometry/scale/intrinsics status for sequences; never window counts."""
    rows, intrinsics_rejections = [], []
    for row in sequence_index.get("sequences") or []:
        native = bool(row.get("native_intrinsics"))
        rows.append({
            "sequence_id": row.get("sequence_id"),
            "video_id": row.get("video_id"),
            "source_frame_range": row.get("source_frame_range"),
            "coordinate_domain": row.get("coordinate_domain"),
            "frames": row.get("frames"),
            "scale_status": row.get("scale_status"),
            "geometry_status": row.get("geometry_status"),
            "intrinsics_source": row.get("intrinsics_source"),
            "native_intrinsics": native,
        })
        if native:
            intrinsics_rejections.append({
                "sequence_id": row.get("sequence_id"),
                "reason": "unverified_native_intrinsics"})
    geometry_rejections = _sanitize(
        _redact(snapshot.get("geometry_rejections") or []))
    segment_rejections = _sanitize(
        _redact(snapshot.get("segment_rejections") or []))
    rejected_sequences = _sanitize(
        _redact(snapshot.get("sequence_rejections") or []))
    scale_rejections = [
        row for row in rejected_sequences
        if isinstance(row, dict)
        and row.get("reason") in {"unverified_scale", "unknown_scale"}]
    return {"schema_version": REPORTS_SCHEMA_VERSION, "stage": "geometry",
            "execution": "succeeded" if rows else "not_applicable",
            "reason": None if rows else "no_sequence_clips",
            "thresholds": None,
            "metrics": {
                "sequences": len(rows),
                "frames": sum(row.get("frames") or 0 for row in rows),
                "rejected_ranges": len(geometry_rejections)
                                   + len(segment_rejections)
                                   + len(scale_rejections),
                "unverified_native_intrinsics": len(intrinsics_rejections)},
            "inputs": [], "sequences": rows,
            "rejections": geometry_rejections,
            "segment_rejections": segment_rejections,
            "scale_rejections": scale_rejections,
            "intrinsics_rejections": intrinsics_rejections,
            "evidence": []}


def sequence_sampling_report(sequence_index):
    """Sampling is deferred to downstream training; no zero-window success is invented."""
    rows = [{
        "sequence_id": row.get("sequence_id"),
        "video_id": row.get("video_id"),
        "source_frame_range": row.get("source_frame_range"),
        "frames": row.get("frames"),
        "windows": None,
    } for row in sequence_index.get("sequences") or []]
    return {"schema_version": REPORTS_SCHEMA_VERSION, "stage": "sampling",
            "execution": "not_executed", "reason": "deferred_to_training",
            "thresholds": None,
            "metrics": {"sequences": len(rows),
                        "frames": sum(row.get("frames") or 0 for row in rows),
                        "windows": None},
            "inputs": [], "sequences": rows, "evidence": []}


def sequence_summary(snapshot, sequence_index, evidence, dataset_id):
    inputs, quality, questions = input_views(snapshot)
    for name in STAGE_ORDER:
        stage = (snapshot.get("stages") or {}).get(name)
        if isinstance(stage, dict) \
                and stage.get("execution") in {"failed", "blocked"}:
            questions.append(
                f"{name}: {stage.get('reason') or stage['execution']}")
    rejected_sequences = snapshot.get("sequence_rejections") or []
    for rejection in rejected_sequences:
        if isinstance(rejection, dict):
            label = (rejection.get("sequence_id")
                     or rejection.get("video_id") or "sequence")
            questions.append(
                f"{label}: {rejection.get('reason') or 'rejected'}")
    counts = sequence_index.get("counts") or {}
    rows = sequence_index.get("sequences") or []
    data_bytes = sum(int(row.get("size") or 0)
                     for row in sequence_index.get("files") or [])
    data_bytes += sum(int(row.get("size") or 0) for row in evidence)
    elapsed = snapshot.get("elapsed_seconds")
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool):
        elapsed = None
    return {"schema_version": REPORTS_SCHEMA_VERSION,
            "dataset_id": dataset_id,
            "run_id": snapshot.get("run_id"),
            "inputs": inputs,
            "input_counts": dict(
                input_counts(inputs),
                alias_inputs=sum(len(row.get("aliases") or [])
                                 for row in sequence_index.get(
                                     "sources") or [])),
            "sequence_counts": {
                "inputs": counts.get("inputs", 0),
                "videos": counts.get("videos", 0),
                "sequences": counts.get("sequences", len(rows)),
                "frames": counts.get(
                    "frames", sum(row.get("frames") or 0 for row in rows))},
            "window_counts": None,
            "segment_rejections": _sanitize(
                _redact(snapshot.get("segment_rejections") or [])),
            "geometry_rejections": _sanitize(
                _redact(snapshot.get("geometry_rejections") or [])),
            "sequence_rejections": _sanitize(_redact(rejected_sequences)),
            "rejection_reasons": dict(sorted(Counter(
                reason for row in inputs for reason in row["reasons"]).items())),
            "data_bytes": data_bytes,
            "quality": quality,
            "elapsed_seconds": elapsed,
            "elapsed_seconds_reason": None if elapsed is not None else "not_reported",
            "review_questions": questions,
            "evidence_count": len(evidence)}
