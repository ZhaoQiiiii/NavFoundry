"""Package-level review state: move-safe reads and append-only human decisions.

Frozen files are verified against the root manifest; decisions live only in the
package's review decisions file, protected by a blocking runtime lock and an
idempotent request id. v2 packages scope reads and decisions per source video;
v1 keeps its original root review behaviour. Runtime code never imports the web
layer.
"""

import fcntl
import json
import os
import re
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from video2data.common.storage.local import check_files, read_json, safe_child, sha256
from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    DECISIONS_PATH,
    SEQUENCE_BUNDLE_SCHEMA_VERSION,
    SEQUENCE_BUNDLE_SCHEMA_VERSION_V2,
    UNSUPPORTED_BUNDLE_SCHEMAS,
    resolve_sequence_layout,
    source_directory,
    validate_sequence_bundle_manifest,
    validate_sequence_index,
)

REVIEW_LOCK_PATH = "review/.review.lock"
DECISIONS = {"keep", "reject", "pending"}
SAFE_RANGE = re.compile(r"^[A-Za-z0-9_.-]+$")
BUNDLE_CACHE = {}


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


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


def _read_decisions(bundle_dir, relative=DECISIONS_PATH):
    path = safe_child(bundle_dir, relative)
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


def sequence_inventory_signature(bundle_dir, manifest, index, layout):
    rows = [dict(row) for row in manifest["files"]]
    data_root = layout["data_root"]
    rows += [dict(row, path=(row["path"] if data_root == "."
                             else data_root + "/" + row["path"]))
             for row in index["files"]]
    rows.append({"path": layout["index_path"]})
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
                     + list(manifest["reports"].get("stages") or [])):
        payload = read_json(safe_child(bundle_dir, relative))
        name = payload.get("stage") or Path(relative).stem
        reports[name] = payload
    return reports


def read_source_reports(bundle_dir, source):
    reports = {}
    for relative in source["reports"]["stages"]:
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
    }


def load_index(bundle_dir, manifest, layout):
    index_path = safe_child(bundle_dir, layout["index_path"])
    index_sha256 = sha256(index_path)
    if index_sha256 != manifest["data"]["manifest_sha256"]:
        raise ValueError("sequence_index_changed")
    index = read_json(index_path)
    validate_sequence_index(index)
    if index["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("dataset_id_mismatch")
    try:
        signature = sequence_inventory_signature(
            bundle_dir, manifest, index, layout)
        cached = BUNDLE_CACHE.get(str(bundle_dir.resolve()))
        if (cached is None or cached["signature"] != signature
                or cached.get("schema") != manifest["schema_version"]
                or cached.get("index_sha256") != index_sha256):
            check_files(bundle_dir, manifest["files"])
            check_files(bundle_dir / layout["data_root"], index["files"])
            BUNDLE_CACHE[str(bundle_dir.resolve())] = {
                "signature": signature,
                "schema": manifest["schema_version"],
                "index_sha256": index_sha256}
    except OSError as error:
        raise ValueError("bundle_inventory_missing: " + str(error)) from None
    return index, index_sha256


def scoped_index(index, source):
    rows = [row for row in index["sequences"]
            if row["video_id"] == source["video_id"]]
    known = {row["path"]: row for row in index["files"]}
    files = [known[path] for row in rows
             for path in row["files"].values() if path in known]
    return {
        "schema_version": index.get("schema_version"),
        "dataset_id": index.get("dataset_id"),
        "export_rules_version": index.get("export_rules_version"),
        "policy": index.get("policy"),
        "sources": [source],
        "sequences": rows,
        "counts": {
            "inputs": len(source.get("aliases") or []),
            "videos": 1,
            "sequences": len(rows),
            "frames": sum(row["frames"] for row in rows),
        },
        "files": files,
    }


def source_row(index, video_id):
    for source in index["sources"]:
        if source["video_id"] == video_id:
            return source
    raise ValueError("unknown_video: " + str(video_id))


def load_managed_dataset(bundle_dir, video_id=None):
    """Read a v1 or v2 package; v2 scopes to one source when video_id is set."""
    bundle_dir = Path(bundle_dir)
    manifest = read_json(bundle_dir / "manifest.json")
    schema = manifest.get("schema_version") if isinstance(manifest, dict) else None
    if schema not in (SEQUENCE_BUNDLE_SCHEMA_VERSION,
                      SEQUENCE_BUNDLE_SCHEMA_VERSION_V2):
        if schema in UNSUPPORTED_BUNDLE_SCHEMAS:
            raise ValueError("unsupported_dataset_format: " + str(schema))
        raise ValueError("unknown_manifest_schema: " + str(schema))
    validate_sequence_bundle_manifest(manifest)
    layout = resolve_sequence_layout(manifest)
    index, _index_sha = load_index(bundle_dir, manifest, layout)

    if layout["version"] == 1:
        if video_id is not None:
            raise ValueError("not_source_scoped")
        reports = read_manifest_reports(bundle_dir, manifest)
        clips = [sequence_review_clip(row) for row in index["sequences"]]
        data = {"kind": "sequence", "root": layout["data_root"],
                "index": index, "sources": index["sources"],
                "clips": clips, "counts": dict(index["counts"])}
        return {"bundle_dir": str(bundle_dir), "manifest": manifest,
                "summary": reports.get("summary"), "reports": reports,
                "clips": clips, "sources": index["sources"],
                "decisions": _read_decisions(bundle_dir), "data": data}

    if video_id is None:
        summary = read_json(
            safe_child(bundle_dir, manifest["reports"]["summary"]))
        duplicates = read_json(
            safe_child(bundle_dir, manifest["reports"]["duplicates"]))
        data = {"kind": "overview", "root": layout["data_root"],
                "index": index, "sources": index["sources"],
                "clips": [], "counts": dict(index["counts"])}
        return {"bundle_dir": str(bundle_dir), "manifest": manifest,
                "summary": summary, "duplicates": duplicates,
                "sources": index["sources"], "clips": [],
                "decisions": [], "data": data}

    source = source_row(index, video_id)
    scoped = scoped_index(index, source)
    summary = read_json(
        safe_child(bundle_dir, source["reports"]["summary"]))
    decisions_path = (source["review_path"].rsplit("/", 1)[0]
                      + "/decisions.jsonl")
    clips = [sequence_review_clip(row) for row in scoped["sequences"]]
    data = {"kind": "sequence", "root": layout["data_root"],
            "index": scoped, "sources": [source], "clips": clips,
            "counts": dict(scoped["counts"])}
    return {"bundle_dir": str(bundle_dir), "manifest": manifest,
            "summary": summary,
            "reports": read_source_reports(bundle_dir, source),
            "clips": clips, "sources": [source],
            "decisions": _read_decisions(bundle_dir, decisions_path),
            "data": data}


def evidence_directory(dataset, video_id, range_id):
    if (dataset.get("data") or {}).get("root") == ".":
        return ("video_%s/reports/evidence/video_%s/%s"
                % (video_id, video_id, range_id))
    return "reports/evidence/video_%s/%s" % (video_id, range_id)


def validate_sequence_target(bundle_dir, dataset, record):
    target_kind = record.get("target_kind")
    clips = {clip["clip_id"]: clip for clip in dataset["clips"]}
    clip_id = record.get("clip_id")
    if target_kind == "clip":
        if clip_id not in clips:
            raise ValueError("unknown_clip")
        return
    if target_kind == "sample":
        raise ValueError("unsupported_review_target")
    if target_kind == "report_range":
        video_id = record.get("video_id")
        if video_id not in {row["video_id"] for row in dataset["sources"]}:
            raise ValueError("unknown_video")
        range_id = record.get("range_id")
        if not isinstance(range_id, str) or not SAFE_RANGE.fullmatch(range_id):
            raise ValueError("unknown_report_range")
        try:
            evidence = safe_child(
                bundle_dir, evidence_directory(dataset, video_id, range_id))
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
    return validate_sequence_target(bundle_dir, dataset, record)


def decision_paths(dataset):
    data = dataset.get("data") or {}
    if data.get("kind") == "sequence" and data.get("root") == ".":
        source = data["sources"][0]
        review = source["review_path"].rsplit("/", 1)[0]
        return review + "/decisions.jsonl", review + "/.review.lock"
    return DECISIONS_PATH, REVIEW_LOCK_PATH


def append_managed_review(bundle_dir, record, video_id=None):
    """Append one decision without touching frozen files; repeated request ids reuse it."""
    bundle_dir = Path(bundle_dir)
    dataset = load_managed_dataset(bundle_dir, video_id)
    if (dataset.get("data") or {}).get("kind") == "overview":
        raise ValueError("video_scope_required")
    if record.get("dataset_id") != dataset["manifest"]["dataset_id"]:
        raise ValueError("wrong_dataset_version")
    if video_id is not None and record.get("video_id") not in (None, video_id):
        raise ValueError("wrong_video_scope")
    request_id = _require_text(record.get("request_id"), "invalid_request_id", 128)
    if record.get("decision") not in DECISIONS:
        raise ValueError("invalid_decision")
    reviewer = _require_text(record.get("reviewer"), "invalid_reviewer", 128)
    comment = record.get("comment", "")
    if not isinstance(comment, str) or len(comment) > 4000:
        raise ValueError("invalid_comment")
    _validate_target(bundle_dir, dataset, record)
    decisions_relative, lock_relative = decision_paths(dataset)
    decision_path = safe_child(bundle_dir, decisions_relative)
    lock_path = safe_child(bundle_dir, lock_relative)
    scoped_video = video_id if video_id is not None else record.get("video_id")
    with _blocking_lock(lock_path):
        for existing in _read_decisions(bundle_dir, decisions_relative):
            if existing.get("request_id") == request_id:
                return existing
        saved = {"review_id": str(uuid.uuid4()), "request_id": request_id,
                 "dataset_id": dataset["manifest"]["dataset_id"],
                 "target_kind": record.get("target_kind"),
                 "clip_id": record.get("clip_id"),
                 "sample_id": record.get("sample_id"),
                 "video_id": scoped_video,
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
