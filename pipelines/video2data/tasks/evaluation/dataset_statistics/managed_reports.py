"""Managed stage reports and package-relative review evidence.

Reports cover every input, including rejected and failed ones, and never turn a
stage that was not executed into a success. Evidence is copied once per source
identity/range; review reads those relative paths instead of the working tree.
No arrays, credentials or absolute working paths enter the reports.
"""
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from video2data.common.storage.local import atomic_json, safe_child, sha256

REPORTS_SCHEMA_VERSION = "zerofoundry-managed-reports-v1"
REPORTS_DIRECTORY = "reports"
STAGE_ORDER = ("register", "quality", "duplicates", "analysis", "source_pose",
               "vipe", "qwen", "semantic_gate", "segments", "publish")
DERIVED_STAGES = ("geometry", "sampling")
SECRET_KEYS = {"api_key", "apikey", "token", "secret", "password", "authorization",
               "credentials", "client_secret"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _sanitize(value):
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _redact(value):
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()
                if str(key).lower() not in SECRET_KEYS}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _safe_name(value, code):
    if not isinstance(value, str) or not SAFE_NAME.fullmatch(value) or value in {".", ".."}:
        raise ValueError(code)
    return value


def _video_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("invalid_evidence_video_id")
    return value


def _input_stage(input_row, name):
    stage = (input_row.get("stages") or {}).get(name)
    if isinstance(stage, dict):
        return stage.get("execution", "not_executed"), stage.get("reason")
    if isinstance(stage, str):
        return stage, None
    return "not_executed", "stage_not_in_input_snapshot"


def _copy_evidence(staging_root, snapshot):
    rows, seen = [], {}
    for item in snapshot.get("evidence") or []:
        video_id = _video_id(item.get("video_id"))
        range_id = _safe_name(item.get("range_id"), "invalid_evidence_range_id")
        kind = item.get("kind") or "evidence"
        filename = item.get("filename") or ("preview.mp4" if kind == "preview"
                                            else "evidence.bin")
        filename = _safe_name(filename, "invalid_evidence_filename")
        source = Path(str(item.get("source_path") or ""))
        if not source.is_file() or source.is_symlink():
            raise ValueError("evidence_source_missing")
        relative = f"reports/evidence/video_{video_id}/{range_id}/{filename}"
        key = (video_id, range_id, filename)
        digest = sha256(source)
        if key in seen:
            if seen[key]["sha256"] != digest:
                raise ValueError("evidence_conflict")
            continue
        destination = safe_child(staging_root, relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if sha256(destination) != digest:
            raise ValueError("evidence_copy_hash_mismatch")
        row = {"path": relative, "video_id": video_id, "range_id": range_id,
               "kind": kind, "clip_id": item.get("clip_id"),
               "size": destination.stat().st_size, "sha256": digest,
               "stage": item.get("stage") or "segments"}
        if item.get("source_frame_range"):
            row["source_frame_range"] = [int(item["source_frame_range"][0]),
                                         int(item["source_frame_range"][1])]
        rows.append(row)
        seen[key] = row
    return rows


def _range_mappings(staging_root, training_manifest, evidence):
    """Record where a training clip is a sub-range of an existing preview."""
    added = []
    for clip in training_manifest.get("clips") or []:
        start, end = clip.get("source_frame_range") or [None, None]
        if start is None or end is None:
            continue
        preview = next((row for row in evidence
                        if row["video_id"] == clip["video_id"]
                        and row["kind"] == "preview"
                        and row.get("source_frame_range")
                        and row["source_frame_range"][0] <= start
                        and row["source_frame_range"][1] >= end), None)
        if preview is None or preview["source_frame_range"] == [start, end]:
            continue
        relative = (preview["path"].rsplit("/", 1)[0]
                    + "/range_mapping_" + _safe_name(clip["clip_id"], "invalid_clip_id")
                    + ".json")
        mapping = {"clip_id": clip["clip_id"],
                   "clip_source_frame_range": [start, end],
                   "preview": preview["path"],
                   "preview_range_id": preview["range_id"],
                   "preview_source_frame_range": preview["source_frame_range"]}
        destination = safe_child(staging_root, relative)
        atomic_json(destination, mapping)
        added.append({"path": relative, "video_id": clip["video_id"],
                      "range_id": preview["range_id"], "kind": "range_mapping",
                      "clip_id": clip["clip_id"],
                      "size": destination.stat().st_size,
                      "sha256": sha256(destination), "stage": "segments",
                      "source_frame_range": [int(start), int(end)]})
    return added


def _stage_report(name, snapshot, training_manifest, evidence):
    stage = (snapshot.get("stages") or {}).get(name)
    if not isinstance(stage, dict):
        execution = "not_executed"
        reason = "stage_not_in_run_snapshot"
        thresholds = metrics = None
    else:
        execution = stage.get("execution") or "not_executed"
        if execution not in {"succeeded", "failed", "blocked", "not_executed"}:
            execution = "not_executed"
        reason = stage.get("reason")
        thresholds = _sanitize(_redact(stage.get("thresholds")))
        metrics = _sanitize(_redact(stage.get("metrics")))
    inputs = []
    for row in snapshot.get("inputs") or []:
        value, input_reason = _input_stage(row, name)
        inputs.append({"sample_id": row.get("sample_id"), "execution": value,
                       "reason": input_reason})
    payload = {"schema_version": REPORTS_SCHEMA_VERSION, "stage": name,
               "execution": execution, "reason": reason,
               "thresholds": thresholds, "metrics": metrics, "inputs": inputs,
               "evidence": [{"path": row["path"], "video_id": row["video_id"],
                             "range_id": row["range_id"], "kind": row["kind"],
                             "clip_id": row["clip_id"]}
                            for row in evidence if row["stage"] == name]}
    if name == "duplicates":
        groups = stage.get("groups") if isinstance(stage, dict) else None
        payload["groups"] = _sanitize(_redact(groups if groups is not None
                                              else snapshot.get("duplicates")))
    if isinstance(stage, dict) and stage.get("results") is not None:
        payload["results"] = _sanitize(_redact(stage.get("results")))
    return payload


def _geometry_report(training_manifest, snapshot):
    clips = training_manifest.get("clips") or []
    rows = [{"clip_id": clip["clip_id"], "video_id": clip["video_id"],
             "source_frame_range": clip.get("source_frame_range"),
             "coordinate_domain": clip.get("coordinate_domain"),
             "frames": clip.get("frames"), "windows": clip.get("windows"),
             "scale_status": clip.get("scale_status"),
             "geometry_status": clip.get("geometry_status")} for clip in clips]
    rejections = _sanitize(_redact(snapshot.get("geometry_rejections") or []))
    return {"schema_version": REPORTS_SCHEMA_VERSION, "stage": "geometry",
            "execution": "succeeded" if clips else "not_applicable",
            "reason": None if clips else "no_training_clips",
            "thresholds": None,
            "metrics": {"clips": len(clips),
                        "frames": sum(clip.get("frames") or 0 for clip in clips),
                        "samples": sum(clip.get("windows") or 0 for clip in clips),
                        "rejected_ranges": len(rejections)},
            "inputs": [], "clips": rows, "rejections": rejections,
            "evidence": []}


def _sampling_report(snapshot, training_manifest):
    sampling = snapshot.get("sampling") or {}
    rows = []
    for clip in training_manifest.get("clips") or []:
        entry = sampling.get(clip["clip_id"])
        row = {"clip_id": clip["clip_id"], "video_id": clip["video_id"],
               "source_frame_range": clip.get("source_frame_range"),
               "geometry_status": clip.get("geometry_status"),
               "windows": clip.get("windows", 0)}
        if isinstance(entry, dict):
            row["counts"] = _sanitize(_redact(entry.get("counts")))
            row["rejections"] = _sanitize(_redact(entry.get("rejections")))
            row["reason"] = None
        else:
            row["counts"] = {"kept": clip.get("windows", 0), "candidates": None,
                             "rejected": None}
            row["rejections"] = None
            row["reason"] = "sampling_counts_not_reported"
        rows.append(row)
    clips = training_manifest.get("clips") or []
    return {"schema_version": REPORTS_SCHEMA_VERSION, "stage": "sampling",
            "execution": "succeeded" if clips else "not_applicable",
            "reason": None if clips else "no_training_clips",
            "thresholds": None,
            "metrics": {"samples": sum(row["windows"] for row in rows)},
            "inputs": [], "clips": rows, "evidence": []}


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


def _summary(snapshot, training_manifest, evidence):
    inputs, quality, questions = input_views(snapshot)
    for name in STAGE_ORDER:
        stage = (snapshot.get("stages") or {}).get(name)
        if isinstance(stage, dict) and stage.get("execution") in {"failed", "blocked"}:
            questions.append(f"{name}: {stage.get('reason') or stage['execution']}")
    counts = training_manifest.get("counts") or {}
    clips = training_manifest.get("clips") or []
    sampling = snapshot.get("sampling") or {}
    rejected_windows, rejected_reason = None, "sampling_not_reported"
    if isinstance(sampling, dict) and sampling:
        rejected_windows, complete = 0, True
        for entry in sampling.values():
            value = ((entry.get("counts") or {}).get("rejected")
                     if isinstance(entry, dict) else None)
            if value is None:
                complete = False
                break
            rejected_windows += int(value)
        if complete:
            rejected_reason = None
        else:
            rejected_windows = None
    data_bytes = sum(int(row.get("size") or 0)
                     for row in training_manifest.get("files") or [])
    data_bytes += sum(int(row.get("size") or 0) for row in evidence)
    elapsed = snapshot.get("elapsed_seconds")
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool):
        elapsed = None
    return {"schema_version": REPORTS_SCHEMA_VERSION,
            "dataset_id": training_manifest.get("dataset_id"),
            "run_id": snapshot.get("run_id"),
            "inputs": inputs,
            "input_counts": dict(
                input_counts(inputs),
                alias_inputs=sum(len(row.get("aliases") or [])
                                 for row in training_manifest.get(
                                     "sources") or [])),
            "window_counts": {"clips": counts.get("clips", len(clips)),
                              "samples": counts.get("samples", 0),
                              "empty_clips": [clip["clip_id"] for clip in clips
                                              if not clip.get("windows")],
                              "rejected_windows": rejected_windows,
                              "rejected_windows_reason": rejected_reason},
            "segment_rejections": _sanitize(
                _redact(snapshot.get("segment_rejections") or [])),
            "rejection_reasons": dict(sorted(Counter(
                reason for row in inputs for reason in row["reasons"]).items())),
            "data_bytes": data_bytes,
            "quality": quality,
            "elapsed_seconds": elapsed,
            "elapsed_seconds_reason": None if elapsed is not None else "not_reported",
            "review_questions": questions,
            "evidence_count": len(evidence)}


def write_managed_reports(staging_root, run_snapshot, training_manifest, policy):
    """Write summary, every stage report and deduplicated package-relative evidence."""
    staging_root = Path(staging_root)
    reports_root = staging_root / REPORTS_DIRECTORY
    reports_root.mkdir(parents=True, exist_ok=True)
    evidence = _copy_evidence(staging_root, run_snapshot)
    evidence.extend(_range_mappings(staging_root, training_manifest, list(evidence)))
    stages = {}
    for name in STAGE_ORDER:
        payload = _stage_report(name, run_snapshot, training_manifest, evidence)
        path = f"reports/stages/{name}.json"
        atomic_json(reports_root / "stages" / (name + ".json"), payload)
        stages[name] = path
    derived = {}
    for name, payload in (("geometry", _geometry_report(training_manifest, run_snapshot)),
                          ("sampling", _sampling_report(run_snapshot, training_manifest))):
        path = f"reports/stages/{name}.json"
        atomic_json(reports_root / "stages" / (name + ".json"), payload)
        derived[name] = path
    summary = _summary(run_snapshot, training_manifest, evidence)
    atomic_json(reports_root / "summary.json", summary)
    return {"summary": summary, "summary_path": "reports/summary.json",
            "reports": {**stages, **derived}, "evidence": evidence,
            "counts": {"inputs": len(summary["inputs"]),
                       "evidence": len(evidence)}}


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
    """Sampling is deferred to ZeroWAM; no zero-window success is invented."""
    rows = [{
        "sequence_id": row.get("sequence_id"),
        "video_id": row.get("video_id"),
        "source_frame_range": row.get("source_frame_range"),
        "frames": row.get("frames"),
        "windows": None,
    } for row in sequence_index.get("sequences") or []]
    return {"schema_version": REPORTS_SCHEMA_VERSION, "stage": "sampling",
            "execution": "not_executed", "reason": "deferred_to_zerowam",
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


def write_sequence_reports(staging_root, run_snapshot, sequence_index, policy):
    """Write reports for sequence-v1 without constructing training windows."""
    staging_root = Path(staging_root)
    reports_root = staging_root / REPORTS_DIRECTORY
    reports_root.mkdir(parents=True, exist_ok=True)
    evidence = _copy_evidence(staging_root, run_snapshot)
    stages = {}
    for name in STAGE_ORDER:
        payload = _stage_report(name, run_snapshot, {}, evidence)
        path = f"reports/stages/{name}.json"
        atomic_json(reports_root / "stages" / (name + ".json"), payload)
        stages[name] = path
    derived = {}
    for name, payload in (
            ("geometry", sequence_geometry_report(sequence_index, run_snapshot)),
            ("sampling", sequence_sampling_report(sequence_index))):
        path = f"reports/stages/{name}.json"
        atomic_json(reports_root / "stages" / (name + ".json"), payload)
        derived[name] = path
    dataset_id = (sequence_index.get("dataset_id")
                  or (policy or {}).get("dataset_id"))
    summary = sequence_summary(run_snapshot, sequence_index, evidence,
                               dataset_id)
    atomic_json(reports_root / "summary.json", summary)
    return {"summary": summary, "summary_path": "reports/summary.json",
            "reports": {**stages, **derived}, "evidence": evidence,
            "counts": {"inputs": len(summary["inputs"]),
                       "evidence": len(evidence)}}
