"""Package-level review state: move-safe reads and append-only human decisions.

Frozen files are verified against the root manifest; decisions live only in
review/decisions.jsonl, protected by a blocking runtime lock and an idempotent
request id. Runtime code never imports the web layer.
"""
import fcntl
import json
import os
import re
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from video2data.common.storage.local import check_files, read_json, safe_child, sha256
from video2data.tasks.conversion.dataset_export.managed_bundle_contract import (
    DECISIONS_PATH,
    validate_managed_manifest,
    validate_training_manifest,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    SEQUENCES_DIRECTORY,
    SEQUENCE_BUNDLE_SCHEMA_VERSION,
    validate_sequence_bundle_manifest,
    validate_sequence_index,
)

REVIEW_LOCK_PATH = "review/.review.lock"
DECISIONS = {"keep", "reject", "pending"}
SAFE_RANGE = re.compile(r"^[A-Za-z0-9_.-]+$")
BUNDLE_CACHE = {}


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _inventory_signature(bundle_dir, manifest, training):
    rows = list(manifest["files"]) + [
        dict(row, path="training/" + row["path"]) for row in training["files"]]
    signature = []
    for row in rows:
        path = bundle_dir / row["path"]
        stat = path.stat()
        signature.append((row["path"], row["size"], stat.st_size,
                          stat.st_mtime_ns, stat.st_ino))
    return tuple(signature)


def _require_text(value, code, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(code)
    return value


@contextmanager
def _blocking_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_decisions(bundle_dir):
    path = safe_child(bundle_dir, DECISIONS_PATH)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            raise ValueError("decisions_corrupt") from None
    return rows


def sequence_inventory_signature(bundle_dir, manifest, index):
    rows = [dict(row) for row in manifest["files"]]
    rows += [dict(row, path=SEQUENCES_DIRECTORY + "/" + row["path"])
             for row in index["files"]]
    rows.append({"path": manifest["data"]["manifest"]})
    signature = []
    for row in rows:
        path = bundle_dir / row["path"]
        stat = path.stat()
        signature.append((row["path"], row.get("size"), stat.st_size,
                          stat.st_mtime_ns, stat.st_ino))
    return tuple(signature)


def read_manifest_reports(bundle_dir, manifest):
    reports = {}
    for relative in ([manifest["reports"]["summary"]]
                     + list(manifest["reports"]["stages"])):
        payload = read_json(safe_child(bundle_dir, relative))
        name = payload.get("stage") or Path(relative).stem
        reports[name] = payload
    return reports


def sequence_review_clip(row):
    return {
        "clip_id": row["sequence_id"],
        "sequence_id": row["sequence_id"],
        "video_id": row["video_id"],
        "relative_path": row["relative_path"],
        "source_frame_range": row["source_frame_range"],
        "analysis_window_id": row["analysis_window_id"],
        "coordinate_domain": row["coordinate_domain"],
        "split": row["split"],
        "frames": row["frames"],
        "scale_status": row["scale_status"],
        "geometry_status": row["geometry_status"],
        "record_color": row["record_color"],
        "intrinsics_source": row.get("intrinsics_source"),
        "native_intrinsics": bool(row.get("native_intrinsics")),
        "files": dict(row["files"]),
        "sample_ids": [],
        "sample_derivation_available": False,
    }


def load_sequence_package(bundle_dir, manifest):
    index_path = safe_child(bundle_dir, manifest["data"]["manifest"])
    index_sha256 = sha256(index_path)
    if index_sha256 != manifest["data"]["manifest_sha256"]:
        raise ValueError("sequence_index_changed")
    index = read_json(index_path)
    validate_sequence_index(index)
    if index["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("dataset_id_mismatch")
    try:
        signature = sequence_inventory_signature(bundle_dir, manifest, index)
        cached = BUNDLE_CACHE.get(str(bundle_dir.resolve()))
        if (cached is None or cached["signature"] != signature
                or cached.get("schema") != manifest["schema_version"]
                or cached.get("index_sha256") != index_sha256):
            check_files(bundle_dir, manifest["files"])
            check_files(bundle_dir / SEQUENCES_DIRECTORY, index["files"])
            BUNDLE_CACHE[str(bundle_dir.resolve())] = {
                "signature": signature,
                "schema": manifest["schema_version"],
                "index_sha256": index_sha256}
    except OSError as error:
        raise ValueError("bundle_inventory_missing: " + str(error)) from None
    reports = read_manifest_reports(bundle_dir, manifest)
    clips = [sequence_review_clip(row) for row in index["sequences"]]
    data = {"kind": "sequence", "root": SEQUENCES_DIRECTORY,
            "index": index, "sources": index["sources"],
            "clips": clips, "counts": dict(index["counts"])}
    return {"bundle_dir": str(bundle_dir), "manifest": manifest,
            "summary": reports.get("summary"), "reports": reports,
            "clips": clips, "sources": index["sources"],
            "decisions": _read_decisions(bundle_dir), "data": data}


def load_managed_dataset(bundle_dir):
    """Read manifest, index, reports and decisions from the package only."""
    bundle_dir = Path(bundle_dir)
    manifest = read_json(bundle_dir / "manifest.json")
    if manifest.get("schema_version") == SEQUENCE_BUNDLE_SCHEMA_VERSION:
        validate_sequence_bundle_manifest(manifest)
        return load_sequence_package(bundle_dir, manifest)
    validate_managed_manifest(manifest)
    training_path = safe_child(bundle_dir, manifest["training"]["manifest"])
    if sha256(training_path) != manifest["training"]["manifest_sha256"]:
        raise ValueError("training_manifest_changed")
    training = read_json(training_path)
    validate_training_manifest(training)
    if training["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("dataset_id_mismatch")
    try:
        signature = _inventory_signature(bundle_dir, manifest, training)
        cached = BUNDLE_CACHE.get(str(bundle_dir.resolve()))
        if cached is None or cached["signature"] != signature:
            check_files(bundle_dir, manifest["files"])
            check_files(bundle_dir / "training", training["files"])
            BUNDLE_CACHE[str(bundle_dir.resolve())] = {
                "signature": signature,
                "manifest_sha256": manifest["training"]["manifest_sha256"]}
    except OSError as error:
        raise ValueError("bundle_inventory_missing: " + str(error)) from None
    reports = read_manifest_reports(bundle_dir, manifest)
    data = {"kind": "training", "root": "training", "index": training,
            "sources": training["sources"],
            "clips": [dict(clip, sample_derivation_available=True)
                      for clip in training["clips"]],
            "counts": dict(training["counts"])}
    return {"bundle_dir": str(bundle_dir), "manifest": manifest,
            "training": training, "summary": reports.get("summary"),
            "reports": reports, "clips": training["clips"],
            "sources": training["sources"],
            "decisions": _read_decisions(bundle_dir), "data": data}


def _sample_ids(training_root, clip):
    with np.load(safe_child(training_root, clip["files"]["samples"]),
                 allow_pickle=False) as samples:
        return {str(value) for value in np.asarray(samples["sample_ids"]).tolist()}


def validate_sequence_target(bundle_dir, dataset, record):
    target_kind = record.get("target_kind")
    clips = {clip["clip_id"]: clip for clip in dataset["clips"]}
    clip_id = record.get("clip_id")
    if target_kind == "clip":
        if clip_id not in clips:
            raise ValueError("unknown_clip")
        return
    if target_kind == "sample":
        raise ValueError("sample_derivation_not_available")
    if target_kind == "report_range":
        video_id = record.get("video_id")
        if video_id not in {row["video_id"] for row in dataset["sources"]}:
            raise ValueError("unknown_video")
        range_id = record.get("range_id")
        if not isinstance(range_id, str) or not SAFE_RANGE.fullmatch(range_id):
            raise ValueError("unknown_report_range")
        try:
            evidence = safe_child(
                bundle_dir, f"reports/evidence/video_{video_id}/{range_id}")
        except ValueError:
            evidence = None
        trained_ranges = {clip.get("analysis_window_id")
                          for clip in clips.values()
                          if clip.get("video_id") == video_id}
        if ((evidence is None or not evidence.is_dir())
                and range_id not in trained_ranges):
            raise ValueError("unknown_report_range")
        return
    raise ValueError("invalid_target_kind")


def _validate_target(bundle_dir, dataset, record):
    if (dataset.get("data") or {}).get("kind") == "sequence":
        return validate_sequence_target(bundle_dir, dataset, record)
    target_kind = record.get("target_kind")
    clips = {clip["clip_id"]: clip for clip in dataset["clips"]}
    clip_id = record.get("clip_id")
    if target_kind == "clip":
        if clip_id not in clips:
            raise ValueError("unknown_clip")
    elif target_kind == "sample":
        if clip_id not in clips:
            raise ValueError("unknown_clip")
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in _sample_ids(
                Path(bundle_dir) / "training", clips[clip_id]):
            raise ValueError("unknown_sample")
    elif target_kind == "report_range":
        video_id = record.get("video_id")
        if video_id not in {row["video_id"] for row in dataset["sources"]}:
            raise ValueError("unknown_video")
        range_id = record.get("range_id")
        if not isinstance(range_id, str) or not SAFE_RANGE.fullmatch(range_id):
            raise ValueError("unknown_report_range")
        try:
            evidence = safe_child(
                bundle_dir, f"reports/evidence/video_{video_id}/{range_id}")
        except ValueError:
            evidence = None
        trained_ranges = {clip.get("analysis_window_id")
                          for clip in clips.values()
                          if clip.get("video_id") == video_id}
        if (evidence is None or not evidence.is_dir()) and range_id not in trained_ranges:
            raise ValueError("unknown_report_range")
    else:
        raise ValueError("invalid_target_kind")


def append_managed_review(bundle_dir, record):
    """Append one decision without touching frozen files; repeated request ids reuse it."""
    bundle_dir = Path(bundle_dir)
    dataset = load_managed_dataset(bundle_dir)
    if record.get("dataset_id") != dataset["manifest"]["dataset_id"]:
        raise ValueError("wrong_dataset_version")
    request_id = _require_text(record.get("request_id"), "invalid_request_id", 128)
    if record.get("decision") not in DECISIONS:
        raise ValueError("invalid_decision")
    reviewer = _require_text(record.get("reviewer"), "invalid_reviewer", 128)
    comment = record.get("comment", "")
    if not isinstance(comment, str) or len(comment) > 4000:
        raise ValueError("invalid_comment")
    _validate_target(bundle_dir, dataset, record)
    decision_path = safe_child(bundle_dir, DECISIONS_PATH)
    lock_path = safe_child(bundle_dir, REVIEW_LOCK_PATH)
    with _blocking_lock(lock_path):
        for existing in _read_decisions(bundle_dir):
            if existing.get("request_id") == request_id:
                return existing
        saved = {"review_id": str(uuid.uuid4()), "request_id": request_id,
                 "dataset_id": dataset["manifest"]["dataset_id"],
                 "target_kind": record.get("target_kind"),
                 "clip_id": record.get("clip_id"),
                 "sample_id": record.get("sample_id"),
                 "video_id": record.get("video_id"),
                 "range_id": record.get("range_id"),
                 "decision": record["decision"], "reviewer": reviewer,
                 "comment": comment, "created_at": _utc_now(),
                 "training_eligible": False,
                 "manifest_sha256": sha256(bundle_dir / "manifest.json")}
        decision_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(saved, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
        with decision_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    return saved
