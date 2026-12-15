#!/usr/bin/env python3
"""Formal scene sample layout: naming, discovery and identity checks.

A scene may contain flat formal sequences (``group_001_target_001`` or
``group_000_continuous``) and legacy numeric groups (``<group>/<target>``).
Discovery never mutates files and raises ``SceneLayoutError`` for identity
conflicts or symlinks instead of letting a caller treat the scene as empty.
"""

import json
import re
from pathlib import Path

SAMPLE_SCHEMA = "zero-foundry/sample-v1"
FLAT_TARGET_PATTERN = re.compile(r"^group_(\d{3,})_target_(\d{3,})$")
FLAT_CONTINUOUS_PATTERN = re.compile(r"^group_(\d{3,})_continuous$")
DIGITS_PATTERN = re.compile(r"^\d+$")
IDENTITY_FIELDS = ("group_id", "target_index", "sequence_id")


class SceneLayoutError(ValueError):
    """A scene contains conflicting or unsafe formal sample paths."""


def canonical_group_id(group_id):
    """Return the canonical non-negative decimal group id."""
    if isinstance(group_id, bool):
        raise SceneLayoutError("invalid_group_id")
    if isinstance(group_id, int):
        value = group_id
    elif isinstance(group_id, str) and DIGITS_PATTERN.fullmatch(group_id):
        value = int(group_id)
    else:
        raise SceneLayoutError("invalid_group_id")
    if value < 0:
        raise SceneLayoutError("invalid_group_id")
    return str(value)


def scene_sequence_name(group_id, target_index):
    """Encode a scene sequence as ``group_<g>_target_<t>`` or ``_continuous``."""
    group = canonical_group_id(group_id)
    if target_index is None:
        return "group_%03d_continuous" % int(group)
    if (isinstance(target_index, bool)
            or not isinstance(target_index, int)
            or target_index <= 0):
        raise SceneLayoutError("invalid_target_index")
    return "group_%03d_target_%03d" % (int(group), target_index)


def read_record(directory):
    """Return ``(record, problem)``; a symlinked record is a layout error."""
    path = directory / "record.json"
    if path.is_symlink():
        raise SceneLayoutError("symlink_not_allowed: " + str(path))
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing_record"
    except (OSError, ValueError):
        return None, "invalid_record"
    if not isinstance(payload, dict):
        return None, "invalid_record"
    return payload, None


def record_is_published(record):
    if not isinstance(record, dict):
        return False
    exit_code = record.get("exit_code")
    return (
        record.get("schema") == SAMPLE_SCHEMA
        and record.get("status") == "ok"
        and not isinstance(exit_code, bool)
        and exit_code == 0
    )


def declared_identity(record):
    """Return the identity fields present in the record, validating their types."""
    if not isinstance(record, dict):
        return {}
    identity = {}
    if "group_id" in record:
        identity["group_id"] = canonical_group_id(record["group_id"])
    if "target_index" in record:
        value = record["target_index"]
        if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
                or value <= 0):
            raise SceneLayoutError("invalid_target_index")
        identity["target_index"] = value
    if "sequence_id" in record:
        value = record["sequence_id"]
        if not isinstance(value, str) or not value.strip():
            raise SceneLayoutError("invalid_record_sequence_id")
        identity["sequence_id"] = value
    return identity


def flat_row(directory, group_id, target_index, record, problem):
    sequence_id = scene_sequence_name(group_id, target_index)
    published = record_is_published(record)
    if record is not None:
        declared = declared_identity(record)
        if not declared:
            problem = problem or "record_identity_missing"
            published = False
        else:
            missing = [key for key in IDENTITY_FIELDS if key not in declared]
            if missing:
                problem = problem or "record_identity_missing"
                published = False
            expected = {"group_id": group_id, "target_index": target_index,
                        "sequence_id": sequence_id}
            for key, value in declared.items():
                if value != expected[key]:
                    raise SceneLayoutError(
                        "record_identity_conflict: " + str(directory))
    return {
        "directory": directory,
        "sequence_id": sequence_id,
        "group_id": group_id,
        "target_index": target_index,
        "record": record,
        "published": published,
        "layout": "flat",
        "problem": problem,
    }


def grouped_row(directory, group_id, target_index, record, problem):
    published = record_is_published(record)
    sequence_id = scene_sequence_name(group_id, target_index)
    if record is not None:
        declared = declared_identity(record)
        if "group_id" in declared and declared["group_id"] != group_id:
            raise SceneLayoutError(
                "record_identity_conflict: " + str(directory))
        if "target_index" in declared \
                and declared["target_index"] != target_index:
            raise SceneLayoutError(
                "record_identity_conflict: " + str(directory))
        sequence_id = declared.get("sequence_id", sequence_id)
    return {
        "directory": directory,
        "sequence_id": sequence_id,
        "group_id": group_id,
        "target_index": target_index,
        "record": record,
        "published": published,
        "layout": "grouped",
        "problem": problem,
    }


def is_formal_flat_name(name):
    return bool(FLAT_TARGET_PATTERN.fullmatch(name)
                or FLAT_CONTINUOUS_PATTERN.fullmatch(name))


def parse_flat_name(name):
    match = FLAT_TARGET_PATTERN.fullmatch(name)
    if match:
        return canonical_group_id(match.group(1)), int(match.group(2))
    match = FLAT_CONTINUOUS_PATTERN.fullmatch(name)
    if match:
        return canonical_group_id(match.group(1)), None
    return None


def candidate_rows(scene_dir):
    rows = []
    try:
        entries = sorted(scene_dir.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return rows
    for entry in entries:
        if entry.is_symlink():
            if is_formal_flat_name(entry.name) or DIGITS_PATTERN.fullmatch(entry.name):
                raise SceneLayoutError("symlink_not_allowed: " + str(entry))
            continue
        if not entry.is_dir():
            continue
        parsed = parse_flat_name(entry.name)
        if parsed is not None:
            group_id, target_index = parsed
            record, problem = read_record(entry)
            rows.append(flat_row(entry, group_id, target_index, record, problem))
            continue
        if not DIGITS_PATTERN.fullmatch(entry.name):
            continue
        group_id = canonical_group_id(entry.name)
        try:
            targets = sorted(entry.iterdir(), key=lambda target: target.name)
        except OSError:
            continue
        for target in targets:
            if target.is_symlink():
                if DIGITS_PATTERN.fullmatch(target.name):
                    raise SceneLayoutError("symlink_not_allowed: " + str(target))
                continue
            if not target.is_dir() or not DIGITS_PATTERN.fullmatch(target.name):
                continue
            target_index = int(target.name)
            if target_index <= 0:
                continue
            record, problem = read_record(target)
            rows.append(grouped_row(target, group_id, target_index,
                                    record, problem))
    return rows


def select_rows(rows, group_id):
    """Resolve duplicate identities and return one row per logical sample."""
    selected = {}
    published_sequences = {}
    for row in rows:
        if group_id is not None and row["group_id"] != group_id:
            continue
        key = (row["group_id"], row["target_index"])
        if row["published"]:
            if key in selected and selected[key]["published"]:
                raise SceneLayoutError(
                    "duplicate_published_identity: %s/%s"
                    % (row["group_id"], row["target_index"]))
            if row["sequence_id"] in published_sequences:
                raise SceneLayoutError(
                    "duplicate_published_sequence: " + row["sequence_id"])
            published_sequences[row["sequence_id"]] = key
        current = selected.get(key)
        if current is None or (row["published"] and not current["published"]):
            selected[key] = row
    return sorted(
        selected.values(),
        key=lambda row: (int(row["group_id"]),
                         0 if row["target_index"] is not None else 1,
                         row["target_index"] or 0))


def list_scene_samples(scene_dir, *, published_only=False, group_id=None):
    """Return formal scene samples with their logical identity and layout."""
    scene_dir = Path(scene_dir)
    if scene_dir.is_symlink():
        raise SceneLayoutError("symlink_not_allowed: " + str(scene_dir))
    if not scene_dir.is_dir():
        return []
    canonical = None if group_id is None else canonical_group_id(group_id)
    rows = select_rows(candidate_rows(scene_dir), canonical)
    if published_only:
        rows = [row for row in rows if row["published"]]
    return rows
