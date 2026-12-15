"""Independent verification for source-scoped sequence dataset packages.

The root manifest decides where the index and sequence data live. The package
keeps one layout: package-root source and sequence directories with per-source
reports/review. Numeric contracts come from the public
``shared.sequence_data`` reader; this module never imports the writer, models
or the workflow.
"""

import json
from pathlib import Path

from video2data.common.storage.local import (
    check_files,
    read_json,
    safe_child,
    sha256,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    SEQUENCE_BUNDLE_SCHEMA_VERSION,
    UNSUPPORTED_BUNDLE_SCHEMAS,
    resolve_sequence_layout,
    validate_sequence_bundle_manifest,
    validate_sequence_index,
)


def load_sequence_validator():
    from shared.sequence_data import validate_sequence
    return validate_sequence


def read_json_object(bundle_dir, relative, label, errors):
    """Read a bundle JSON member as an object, recording a typed failure."""
    try:
        payload = read_json(safe_child(bundle_dir, relative))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        errors.append(label + "_unreadable: " + str(error))
        return None
    if not isinstance(payload, dict):
        errors.append(label + "_invalid: " + relative)
        return None
    return payload


def verify_sequence_reports(bundle_dir, manifest, index, errors):
    listed = {row["path"] for row in manifest["files"]}
    summary = read_json_object(
        bundle_dir, manifest["reports"]["summary"], "summary", errors)
    if summary is not None:
        if summary.get("dataset_id") != manifest["dataset_id"]:
            errors.append("summary_dataset_id_mismatch")
        if summary.get("sequence_counts") != index["counts"]:
            errors.append("summary_sequence_counts_mismatch")
        if summary.get("window_counts") is not None:
            errors.append("summary_window_counts_not_null")
    duplicates = read_json_object(
        bundle_dir, manifest["reports"]["duplicates"],
        "duplicates_report", errors)
    if duplicates is not None:
        groups = duplicates.get("groups")
        if not isinstance(groups, list):
            errors.append("duplicates_report_invalid")
        else:
            for group in groups:
                video_ids = (group.get("video_ids")
                             if isinstance(group, dict) else None)
                if (not isinstance(video_ids, list) or len(video_ids) < 2
                        or any(not isinstance(value, str)
                               or len(value) != 64 for value in video_ids)):
                    errors.append("duplicates_group_invalid")
                    break

    for source in index["sources"]:
        video_id = source["video_id"]
        directory = "video_" + video_id
        for path in (source["source_path"], source["review_path"],
                     source["reports"]["summary"],
                     *source["reports"]["stages"]):
            if path not in listed:
                errors.append("source_reference_not_in_inventory: " + path)
        source_payload = read_json_object(
            bundle_dir, source["source_path"], "source_json", errors)
        if source_payload is not None:
            if source_payload.get("video_id") != video_id:
                errors.append("source_id_mismatch: " + video_id)
            if source_payload.get("status") != source["status"]:
                errors.append("source_status_mismatch: " + video_id)
        source_summary = read_json_object(
            bundle_dir, source["reports"]["summary"],
            "source_summary", errors)
        if source_summary is not None:
            counts = source_summary.get("sequence_counts") or {}
            if not isinstance(counts, dict):
                errors.append("source_summary_counts_invalid: " + video_id)
            elif (counts.get("sequences") != source["counts"]["sequences"]
                    or counts.get("frames") != source["counts"]["frames"]):
                errors.append("source_summary_counts_mismatch: " + video_id)

        stages = set(source["reports"]["stages"])
        for name in ("geometry", "sampling"):
            expected = "%s/reports/stages/%s.json" % (directory, name)
            if expected not in stages:
                errors.append("required_stage_report_missing: " + name)
        sampling_path = "%s/reports/stages/sampling.json" % directory
        if sampling_path in stages:
            sampling = read_json_object(
                bundle_dir, sampling_path, "sampling_report", errors)
            if sampling is not None:
                if sampling.get("execution") != "not_executed" \
                        or sampling.get("reason") != "deferred_to_training":
                    errors.append("sampling_not_deferred")
        evidence_prefix = directory + "/reports/evidence/"
        for relative in source["reports"]["stages"]:
            payload = read_json_object(
                bundle_dir, relative, "stage_report", errors)
            if payload is None:
                continue
            if "execution" not in payload:
                errors.append("stage_report_missing_execution: " + relative)
            evidence_rows = payload.get("evidence") or []
            if not isinstance(evidence_rows, list):
                errors.append("stage_report_evidence_invalid: " + relative)
                continue
            for evidence in evidence_rows:
                if not isinstance(evidence, dict):
                    errors.append(
                        "stage_report_evidence_invalid: " + relative)
                    continue
                path = evidence.get("path", "")
                if not isinstance(path, str) \
                        or not path.startswith(evidence_prefix):
                    errors.append("evidence_scope_mismatch: " + relative)
                    continue
                if path not in listed:
                    errors.append("evidence_not_in_inventory: " + path)
                    continue
                try:
                    safe_child(bundle_dir, path)
                except ValueError:
                    errors.append("evidence_path_unsafe: " + path)


def verify_sequence_records(bundle_dir, index, layout, errors):
    try:
        validate_sequence = load_sequence_validator()
    except ImportError:
        errors.append("sequence_reader_unavailable")
        return
    sequences_root = bundle_dir / layout["data_root"]
    total_frames = 0
    for row in index["sequences"]:
        sequence_id = row["sequence_id"]
        try:
            directory = safe_child(sequences_root, row["relative_path"])
            report = validate_sequence(directory)
            for error in report["errors"][:8]:
                errors.append("%s: %s" % (sequence_id, error))
            record = read_json(directory / "record.json")
            if not isinstance(record, dict):
                errors.append(sequence_id + ": record_invalid")
                continue
            if record.get("sequence_id") != sequence_id:
                errors.append(sequence_id + ": record_sequence_id_mismatch")
            if record.get("source_sha256") != row["video_id"]:
                errors.append(sequence_id + ": record_source_mismatch")
            if record.get("source_frame_range") != row["source_frame_range"]:
                errors.append(sequence_id + ": record_source_range_mismatch")
            if record.get("analysis_window_id") != row["analysis_window_id"]:
                errors.append(sequence_id + ": record_window_mismatch")
            if record.get("coordinate_domain") != row["coordinate_domain"]:
                errors.append(sequence_id + ": record_domain_mismatch")
            if record.get("frames") != row["frames"]:
                errors.append(sequence_id + ": record_frame_count_mismatch")
            if record.get("record_color") != row["record_color"]:
                errors.append(sequence_id + ": record_color_mismatch")
            total_frames += row["frames"]
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            errors.append("%s: %s" % (sequence_id, error))
    if index["counts"]["frames"] != total_frames:
        errors.append("sequence_counts_frames_mismatch")


def verify_completeness(bundle_dir, manifest, index, layout, errors):
    allowed = {"manifest.json"}
    allowed.update(row["path"] for row in manifest["files"])
    if index is not None:
        allowed.add(layout["index_path"])
        data_root = layout["data_root"]
        for row in index["files"]:
            allowed.add(row["path"] if data_root == "."
                        else data_root + "/" + row["path"])
        for source in index["sources"]:
            review = source["review_path"].rsplit("/", 1)[0]
            allowed.add(review + "/decisions.jsonl")
            allowed.add(review + "/.review.lock")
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


def verify_decisions(bundle_dir, index, layout, errors):
    paths = ([source["review_path"].rsplit("/", 1)[0]
              + "/decisions.jsonl" for source in index["sources"]]
             if index is not None else [])
    for relative in paths:
        decisions = bundle_dir / relative
        if decisions.is_symlink():
            errors.append("symlink_not_allowed: " + relative)
            continue
        if not decisions.exists():
            continue
        try:
            for line in decisions.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    json.loads(line)
        except (OSError, json.JSONDecodeError) as error:
            errors.append("decisions_corrupt: " + str(error))


def verify_sequence_dataset(bundle_dir):
    """Return integrity, processing status and counts for a sequence package."""
    bundle_dir = Path(bundle_dir)
    errors = []
    counts = {}
    try:
        manifest = read_json(bundle_dir / "manifest.json")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return {"passed": False, "artifact_integrity_passed": False,
                "processing_complete": False, "sequence_available": False,
                "errors": [str(error)], "counts": {}}

    schema = manifest.get("schema_version") if isinstance(manifest, dict) else None
    if schema != SEQUENCE_BUNDLE_SCHEMA_VERSION:
        if schema in UNSUPPORTED_BUNDLE_SCHEMAS:
            reason = "unsupported_dataset_format: " + str(schema)
        else:
            reason = "unknown_manifest_schema: " + str(schema)
        return {"passed": False, "artifact_integrity_passed": False,
                "processing_complete": False, "sequence_available": False,
                "errors": [reason], "counts": {}}

    try:
        validate_sequence_bundle_manifest(manifest)
        layout = resolve_sequence_layout(manifest)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return {"passed": False, "artifact_integrity_passed": False,
                "processing_complete": False, "sequence_available": False,
                "errors": [str(error)], "counts": {}}

    try:
        check_files(bundle_dir, manifest["files"])
    except (OSError, ValueError) as error:
        errors.append("root_inventory: " + str(error))

    index = None
    try:
        index_path = safe_child(bundle_dir, layout["index_path"])
        if sha256(index_path) != manifest["data"]["manifest_sha256"]:
            errors.append("index_digest_mismatch")
        candidate = read_json(index_path)
        validate_sequence_index(candidate)
        index = candidate
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        errors.append("sequence_index: " + str(error))

    if index is not None:
        try:
            if index.get("dataset_id") != manifest["dataset_id"]:
                errors.append("dataset_id_mismatch")
            if index.get("counts") != manifest.get("counts"):
                errors.append("root_counts_mismatch")
            check_files(bundle_dir / layout["data_root"], index["files"])
        except (OSError, ValueError, KeyError) as error:
            errors.append("sequence_index: " + str(error))

    if index is not None:
        verify_sequence_reports(bundle_dir, manifest, index, errors)
        verify_sequence_records(bundle_dir, index, layout, errors)
        counts = dict(index["counts"])
    verify_completeness(bundle_dir, manifest, index, layout, errors)
    verify_decisions(bundle_dir, index, layout, errors)
    integrity = not errors
    return {"passed": integrity, "artifact_integrity_passed": integrity,
            "processing_complete": bool(manifest.get("processing_complete")),
            "sequence_available": bool(manifest.get("sequence_available")),
            "errors": errors, "counts": counts}
