"""Independent verification for a sequence-v1 dataset package.

Reads the root manifest, the sequence index and every sequence record; numeric
contracts come from the public ``sequence_data`` reader. This module never
imports the writer, models or the workflow, and it never writes a second
completion marker of its own.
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
    SEQUENCES_DIRECTORY,
    SEQUENCE_INDEX_PATH,
    validate_sequence_bundle_manifest,
    validate_sequence_index,
)


def load_sequence_validator():
    from sequence_data import validate_sequence
    return validate_sequence


def verify_sequence_reports(bundle_dir, manifest, index, errors):
    try:
        summary = read_json(
            safe_child(bundle_dir, manifest["reports"]["summary"]))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        errors.append("summary_unreadable: " + str(error))
        summary = None
    if summary is not None:
        if summary.get("dataset_id") != manifest["dataset_id"]:
            errors.append("summary_dataset_id_mismatch")
        if summary.get("sequence_counts") != index["counts"]:
            errors.append("summary_sequence_counts_mismatch")
        if summary.get("window_counts") is not None:
            errors.append("summary_window_counts_not_null")
    listed = {row["path"] for row in manifest["files"]}
    for relative in manifest["reports"]["stages"]:
        try:
            payload = read_json(safe_child(bundle_dir, relative))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append("stage_report_unreadable: " + str(error))
            continue
        if "execution" not in payload:
            errors.append("stage_report_missing_execution: " + relative)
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
    sampling_path = "reports/stages/sampling.json"
    listed_stages = set(manifest["reports"]["stages"])
    required = {
        "geometry": "reports/stages/geometry.json",
        "sampling": sampling_path,
    }
    for name, path in required.items():
        if path not in listed_stages:
            errors.append("required_stage_report_missing: " + name)
    if sampling_path in listed_stages:
        try:
            sampling = read_json(safe_child(bundle_dir, sampling_path))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append("sampling_report_unreadable: " + str(error))
        else:
            if sampling.get("execution") != "not_executed" \
                    or sampling.get("reason") != "deferred_to_zerowam":
                errors.append("sampling_not_deferred")


def verify_sequence_records(bundle_dir, index, errors):
    try:
        validate_sequence = load_sequence_validator()
    except ImportError:
        errors.append("sequence_reader_unavailable")
        return
    sequences_root = bundle_dir / SEQUENCES_DIRECTORY
    total_frames = 0
    for row in index["sequences"]:
        sequence_id = row["sequence_id"]
        try:
            directory = safe_child(sequences_root, row["relative_path"])
            report = validate_sequence(directory)
            for error in report["errors"][:8]:
                errors.append("%s: %s" % (sequence_id, error))
            record = read_json(directory / "record.json")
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


def verify_completeness(bundle_dir, manifest, index, errors):
    allowed = {"manifest.json", "review/decisions.jsonl", "review/.review.lock"}
    allowed.update(row["path"] for row in manifest["files"])
    if index is not None:
        allowed.add(SEQUENCE_INDEX_PATH)
        allowed.update(SEQUENCES_DIRECTORY + "/" + row["path"]
                       for row in index["files"])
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


def verify_decisions(bundle_dir, errors):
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


def verify_sequence_dataset(bundle_dir):
    """Return integrity, processing status and counts for a sequence package."""
    bundle_dir = Path(bundle_dir)
    errors = []
    counts = {}
    try:
        manifest = read_json(bundle_dir / "manifest.json")
        validate_sequence_bundle_manifest(manifest)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return {"passed": False, "artifact_integrity_passed": False,
                "processing_complete": False, "sequence_available": False,
                "training_candidate_available": False,
                "errors": [str(error)], "counts": {}}

    try:
        check_files(bundle_dir, manifest["files"])
    except (OSError, ValueError) as error:
        errors.append("root_inventory: " + str(error))

    index = None
    try:
        index_path = safe_child(bundle_dir, manifest["data"]["manifest"])
        if sha256(index_path) != manifest["data"]["manifest_sha256"]:
            errors.append("index_digest_mismatch")
        index = read_json(index_path)
        validate_sequence_index(index)
        if index.get("dataset_id") != manifest["dataset_id"]:
            errors.append("dataset_id_mismatch")
        if index.get("counts") != manifest.get("counts"):
            errors.append("root_counts_mismatch")
        check_files(bundle_dir / SEQUENCES_DIRECTORY, index["files"])
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        errors.append("sequence_index: " + str(error))

    if index is not None:
        verify_sequence_reports(bundle_dir, manifest, index, errors)
        verify_sequence_records(bundle_dir, index, errors)
        counts = dict(index["counts"])
    verify_completeness(bundle_dir, manifest, index, errors)
    verify_decisions(bundle_dir, errors)
    integrity = not errors
    return {"passed": integrity, "artifact_integrity_passed": integrity,
            "processing_complete": bool(manifest.get("processing_complete")),
            "sequence_available": bool(manifest.get("sequence_available")),
            "training_candidate_available": False,
            "errors": errors, "counts": counts}
