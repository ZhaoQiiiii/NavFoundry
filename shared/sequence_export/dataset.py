"""Shared dataset-level manifest contract, validation and atomic writer.

A dataset manifest (``dataset.json``) references already-written unified
sequences by POSIX relative path.  Validation is payload based and depends
only on the standard library and :mod:`shared.sequence_reader`.
"""

import copy
import json
import os
import time
from pathlib import Path

from shared.sequence_reader import validate_sequence

DATASET_INDEX_SCHEMA = "sequence"
DATASET_INDEX_FILENAME = "dataset.json"
PRODUCERS = ("video2data", "scene2data")

REQUIRED_TOP_LEVEL_KEYS = {
    "schema",
    "producer",
    "dataset_id",
    "generated_at",
    "sources",
    "sequences",
    "counts",
}
REQUIRED_COUNT_KEYS = ("sources", "sequences", "frames")


def reject_json_constant(value):
    raise ValueError("non-finite JSON constant %s" % value)


def is_nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_relative_path(relative_path):
    """Return path components for a safe POSIX relative path or raise."""
    if not is_nonempty_string(relative_path):
        raise ValueError("sequence_index_path_invalid: path must be non-empty")
    if "\\" in relative_path or "\x00" in relative_path:
        raise ValueError(
            "sequence_index_path_invalid: unsafe path %r" % relative_path)
    if relative_path.startswith("/"):
        raise ValueError(
            "sequence_index_path_invalid: absolute path %r" % relative_path)
    parts = relative_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(
            "sequence_index_path_invalid: unsafe path %r" % relative_path)
    return parts


def resolve_sequence_directory(root, relative_path, parts):
    """Resolve a sequence directory under root, rejecting symlink components."""
    current = Path(root)
    for part in parts:
        candidate = current / part
        if candidate.is_symlink():
            raise ValueError(
                "sequence_index_path_invalid: symlink component in %r"
                % relative_path)
        current = candidate
    if not current.is_dir():
        raise ValueError(
            "sequence_index_sequence_invalid: missing directory %r"
            % relative_path)
    return current


def read_record_fields(directory):
    """Read identity fields from record.json, or return None when unavailable."""
    try:
        record = json.loads(
            (Path(directory) / "record.json").read_text(encoding="utf-8"),
            parse_constant=reject_json_constant)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def validate_index(index, *, root=None):
    """Validate the common dataset manifest shape and optionally its payloads."""
    if not isinstance(index, dict):
        raise ValueError("sequence_index_invalid: manifest must be an object")
    if set(index) != REQUIRED_TOP_LEVEL_KEYS:
        raise ValueError(
            "sequence_index_invalid: top-level keys must be %s"
            % ", ".join(sorted(REQUIRED_TOP_LEVEL_KEYS)))
    if index.get("schema") != DATASET_INDEX_SCHEMA:
        raise ValueError(
            "sequence_index_invalid: schema must be %r" % DATASET_INDEX_SCHEMA)
    if index.get("producer") not in PRODUCERS:
        raise ValueError(
            "sequence_index_invalid: producer must be one of %s"
            % ", ".join(PRODUCERS))
    for key in ("dataset_id", "generated_at"):
        if not is_nonempty_string(index.get(key)):
            raise ValueError(
                "sequence_index_invalid: %s must be a non-empty string" % key)

    sources = index.get("sources")
    sequences = index.get("sequences")
    counts = index.get("counts")
    if not isinstance(sources, list) or not isinstance(sequences, list):
        raise ValueError(
            "sequence_index_invalid: sources and sequences must be lists")
    if not isinstance(counts, dict):
        raise ValueError("sequence_index_invalid: counts must be an object")

    source_ids = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("sequence_index_invalid: source row must be an object")
        source_id = source.get("source_id")
        if not is_nonempty_string(source_id):
            raise ValueError(
                "sequence_index_invalid: source_id must be a non-empty string")
        if source_id in source_ids:
            raise ValueError("sequence_index_duplicate_source: " + source_id)
        source_ids.add(source_id)

    sequence_ids = set()
    relative_paths = set()
    total_frames = 0
    for row in sequences:
        if not isinstance(row, dict):
            raise ValueError(
                "sequence_index_invalid: sequence row must be an object")
        sequence_id = row.get("sequence_id")
        source_id = row.get("source_id")
        frames = row.get("frames")
        record_color = row.get("record_color")
        relative_path = row.get("relative_path")
        record_sequence_id = row.get("record_sequence_id", sequence_id)
        if not is_nonempty_string(sequence_id):
            raise ValueError(
                "sequence_index_invalid: sequence_id must be a non-empty string")
        if not is_nonempty_string(source_id):
            raise ValueError(
                "sequence_index_invalid: source_id must be a non-empty string")
        if not is_integer(frames) or frames < 1:
            raise ValueError(
                "sequence_index_invalid: frames must be a positive integer")
        if not isinstance(record_color, bool):
            raise ValueError(
                "sequence_index_invalid: record_color must be a boolean")
        if not isinstance(relative_path, str):
            raise ValueError(
                "sequence_index_invalid: relative_path must be a string")
        if not is_nonempty_string(record_sequence_id):
            raise ValueError(
                "sequence_index_invalid: record_sequence_id must be a "
                "non-empty string")
        if source_id not in source_ids:
            raise ValueError("sequence_index_unknown_source: " + source_id)
        if sequence_id in sequence_ids:
            raise ValueError("sequence_index_duplicate_sequence: " + sequence_id)
        parts = validate_relative_path(relative_path)
        if relative_path in relative_paths:
            raise ValueError("sequence_index_duplicate_path: " + relative_path)
        sequence_ids.add(sequence_id)
        relative_paths.add(relative_path)
        total_frames += frames

        if root is not None:
            directory = resolve_sequence_directory(root, relative_path, parts)
            record = read_record_fields(directory)
            if record is not None:
                if record.get("sequence_id") != record_sequence_id:
                    raise ValueError(
                        "sequence_index_record_mismatch: %s sequence_id"
                        % sequence_id)
                if record.get("frames") != frames:
                    raise ValueError(
                        "sequence_index_record_mismatch: %s frames"
                        % sequence_id)
                if record.get("record_color") != record_color:
                    raise ValueError(
                        "sequence_index_record_mismatch: %s record_color"
                        % sequence_id)
            report = validate_sequence(directory, include_caption=False)
            if not report["passed"]:
                raise ValueError(
                    "sequence_index_sequence_invalid: %s: %s"
                    % (sequence_id, "; ".join(report["errors"][:8])))

    expected_counts = {
        "sources": len(sources),
        "sequences": len(sequences),
        "frames": total_frames,
    }
    for key in REQUIRED_COUNT_KEYS:
        value = counts.get(key)
        if not is_integer(value) or value != expected_counts[key]:
            raise ValueError("sequence_index_counts_mismatch: " + key)


def build_index(*, producer, dataset_id, sources, sequences,
                generated_at=None):
    """Build and validate a common manifest without reading sequence payloads."""
    copied_sources = copy.deepcopy(sources)
    copied_sequences = copy.deepcopy(sequences)
    if not isinstance(copied_sources, list) or not isinstance(
            copied_sequences, list):
        raise ValueError(
            "sequence_index_invalid: sources and sequences must be lists")
    frames = sum(
        row.get("frames", 0)
        for row in copied_sequences
        if isinstance(row, dict) and is_integer(row.get("frames")))
    payload = {
        "schema": DATASET_INDEX_SCHEMA,
        "producer": producer,
        "dataset_id": dataset_id,
        "generated_at": (generated_at if generated_at is not None
                         else time.strftime("%Y-%m-%dT%H:%M:%S%z")),
        "sources": copied_sources,
        "sequences": copied_sequences,
        "counts": {
            "sources": len(copied_sources),
            "sequences": len(copied_sequences),
            "frames": frames,
        },
    }
    validate_index(payload)
    return payload


def load_index(root):
    """Load and shape-validate ``<root>/dataset.json``."""
    path = Path(root) / DATASET_INDEX_FILENAME
    text = path.read_text(encoding="utf-8")
    try:
        index = json.loads(text, parse_constant=reject_json_constant)
    except ValueError as exc:
        raise ValueError("sequence_index_invalid: %s" % exc) from None
    validate_index(index)
    return index


def validate_dataset(root):
    """Validate manifest and referenced sequence payloads without raising."""
    root = Path(root)
    index_path = root / DATASET_INDEX_FILENAME
    if not index_path.is_file():
        return {"passed": False, "errors": ["dataset_index_missing"],
                "counts": {}}
    errors = []
    counts = {}
    try:
        index = load_index(root)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        errors.append(str(exc))
        index = None
    if index is not None:
        raw_counts = index.get("counts")
        if isinstance(raw_counts, dict):
            counts = dict(raw_counts)
        try:
            validate_index(index, root=root)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    return {"passed": not errors, "errors": errors, "counts": counts}


def write_index_atomic(root, index):
    """Validate against ``root`` and atomically replace ``dataset.json``."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError("dataset_directory_missing: %s" % root)
    validate_index(index, root=root)
    path = root / DATASET_INDEX_FILENAME
    tmp = root / (DATASET_INDEX_FILENAME + ".tmp")
    try:
        payload = json.dumps(
            index, ensure_ascii=False, indent=2, sort_keys=True,
            allow_nan=False) + "\n"
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return path
