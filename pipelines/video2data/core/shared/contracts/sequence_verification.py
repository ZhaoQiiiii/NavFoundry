"""Independent verification for source-scoped sequence dataset packages.

A minimal package owns only ``dataset.json``, ``review.html`` and one
``video_<sha>/sequence_<id>/`` directory per indexed sequence. Numeric contracts
come from the public ``shared.sequence_data`` reader; this
module never imports the writer, models or the workflow.
"""

import json
from pathlib import Path

from video2data.core.shared.storage.local import (
    read_json,
    safe_child,
)
from video2data.core.shared.contracts.sequence_bundle import (
    SEQUENCE_FILE_NAMES,
    SEQUENCE_INDEX_PATH,
    SEQUENCE_OPTIONAL_FILE_NAMES,
    SEQUENCE_REVIEW_PAGE_FILENAME,
    validate_sequence_index,
)


def load_sequence_validator():
    from shared.sequence_data import validate_sequence
    return validate_sequence


def sequence_file_names(record_color):
    names = dict(SEQUENCE_FILE_NAMES)
    if record_color:
        names.update(SEQUENCE_OPTIONAL_FILE_NAMES)
    return names


def verify_sequence_records(bundle_dir, index, errors):
    try:
        validate_sequence = load_sequence_validator()
    except ImportError:
        errors.append("sequence_reader_unavailable")
        return
    splits = {source["video_id"]: source["split"]
              for source in index["sources"]}
    total_frames = 0
    for row in index["sequences"]:
        sequence_id = row["sequence_id"]
        try:
            directory = safe_child(bundle_dir, row["relative_path"])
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
            if record.get("frames") != row["frames"]:
                errors.append(sequence_id + ": record_frame_count_mismatch")
            if record.get("record_color") != row["record_color"]:
                errors.append(sequence_id + ": record_color_mismatch")
            if splits.get(row["video_id"]) != row["split"]:
                errors.append(sequence_id + ": split_mismatch")
            total_frames += row["frames"]
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            errors.append("%s: %s" % (sequence_id, error))
    counts = index.get("counts")
    if not isinstance(counts, dict):
        errors.append("sequence_counts_missing")
    else:
        if counts.get("sources") != len(index["sources"]):
            errors.append("sequence_counts_sources_mismatch")
        if counts.get("sequences") != len(index["sequences"]):
            errors.append("sequence_counts_sequences_mismatch")
        if counts.get("frames") != total_frames:
            errors.append("sequence_counts_frames_mismatch")


def verify_completeness(bundle_dir, index, errors):
    allowed = {SEQUENCE_INDEX_PATH, SEQUENCE_REVIEW_PAGE_FILENAME}
    if index is not None:
        for row in index["sequences"]:
            for name in sequence_file_names(row["record_color"]).values():
                allowed.add(row["relative_path"] + "/" + name)
    seen = set()
    for path in bundle_dir.rglob("*"):
        if path.is_symlink():
            errors.append("symlink_not_allowed: "
                          + path.relative_to(bundle_dir).as_posix())
            continue
        if not path.is_file():
            continue
        relative = path.relative_to(bundle_dir).as_posix()
        seen.add(relative)
        if relative not in allowed:
            errors.append("unlisted_file: " + relative)
    for relative in sorted(allowed - seen):
        errors.append("missing_file: " + relative)


def verify_sequence_dataset(bundle_dir):
    """Return integrity, availability and counts for a minimal sequence package."""
    bundle_dir = Path(bundle_dir)
    errors = []
    counts = {}
    if not bundle_dir.is_dir():
        return {"passed": False, "artifact_integrity_passed": False,
                "sequence_available": False,
                "errors": ["bundle_dir_missing"], "counts": {}}

    index = None
    try:
        index_path = safe_child(bundle_dir, SEQUENCE_INDEX_PATH)
        candidate = read_json(index_path)
        validate_sequence_index(candidate)
        index = candidate
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        errors.append("sequence_index: " + str(error))

    if index is not None:
        counts = dict(index["counts"])
        verify_sequence_records(bundle_dir, index, errors)
    verify_completeness(bundle_dir, index, errors)
    integrity = not errors
    return {"passed": integrity, "artifact_integrity_passed": integrity,
            "sequence_available": bool(counts.get("sequences", 0) > 0),
            "errors": errors, "counts": counts}
