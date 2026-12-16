"""Shared report sanitisation, redaction and evidence helpers.

These helpers keep reports free of arrays, credentials and absolute working
paths, and copy evidence exactly once per source/range/filename. They are
shared by managed, source and sequence reports.
"""

import math
import re
import shutil
from pathlib import Path

import numpy as np

from video2data.core.shared.storage.local import safe_child, sha256

REPORTS_SCHEMA_VERSION = "zerofoundry-managed-reports"
SECRET_KEYS = {"api_key", "apikey", "token", "secret", "password",
               "authorization", "credentials", "client_secret"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def sanitize(value):
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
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


def redact(value):
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()
                if str(key).lower() not in SECRET_KEYS}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def safe_name(value, code):
    if not isinstance(value, str) or not SAFE_NAME.fullmatch(value) or value in {".", ".."}:
        raise ValueError(code)
    return value


def video_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("invalid_evidence_video_id")
    return value


def input_stage(input_row, name):
    stage = (input_row.get("stages") or {}).get(name)
    if isinstance(stage, dict):
        return stage.get("execution", "not_executed"), stage.get("reason")
    if isinstance(stage, str):
        return stage, None
    return "not_executed", "stage_not_in_input_snapshot"


def copy_evidence(staging_root, snapshot, prefix="reports/evidence"):
    rows, seen = [], {}
    for item in snapshot.get("evidence") or []:
        evidence_video_id = video_id(item.get("video_id"))
        range_id = safe_name(item.get("range_id"), "invalid_evidence_range_id")
        kind = item.get("kind") or "evidence"
        filename = item.get("filename") or ("preview.mp4" if kind == "preview"
                                            else "evidence.bin")
        filename = safe_name(filename, "invalid_evidence_filename")
        source = Path(str(item.get("source_path") or ""))
        if not source.is_file() or source.is_symlink():
            raise ValueError("evidence_source_missing")
        relative = f"{prefix}/video_{evidence_video_id}/{range_id}/{filename}"
        key = (evidence_video_id, range_id, filename)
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
        row = {"path": relative, "video_id": evidence_video_id,
               "range_id": range_id, "kind": kind, "clip_id": item.get("clip_id"),
               "size": destination.stat().st_size, "sha256": digest,
               "stage": item.get("stage") or "segments"}
        if item.get("source_frame_range"):
            row["source_frame_range"] = [int(item["source_frame_range"][0]),
                                         int(item["source_frame_range"][1])]
        rows.append(row)
        seen[key] = row
    return rows


def stage_report(name, snapshot, evidence):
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
        thresholds = sanitize(redact(stage.get("thresholds")))
        metrics = sanitize(redact(stage.get("metrics")))
    inputs = []
    for row in snapshot.get("inputs") or []:
        value, input_reason = input_stage(row, name)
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
        payload["groups"] = sanitize(redact(groups if groups is not None
                                            else snapshot.get("duplicates")))
    if isinstance(stage, dict) and stage.get("results") is not None:
        payload["results"] = sanitize(redact(stage.get("results")))
    return payload
