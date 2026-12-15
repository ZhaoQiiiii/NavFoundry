"""Sequence-v1 dataset/index contracts, identities and payload validation.

The root manifest owns only reports/review; the sequence index owns sequence
data and records; each record owns its own data files. Validation is payload
only and never imports the writer, models or the workflow.
"""

import re
from pathlib import Path

import jsonschema

from video2data.common.storage.local import digest, read_json

SEQUENCE_RECORD_SCHEMA_VERSION = "zero-foundry/sequence-v1"
SEQUENCE_INDEX_SCHEMA_VERSION = "zero-foundry/sequence-index-v1"
SEQUENCE_BUNDLE_SCHEMA_VERSION = "zero-foundry/sequence-dataset-v1"
SEQUENCE_INDEX_SCHEMA_VERSION_V2 = "zero-foundry/sequence-index-v2"
SEQUENCE_BUNDLE_SCHEMA_VERSION_V2 = "zero-foundry/sequence-dataset-v2"
SOURCE_LAYOUT_VERSION = "source-layout-v2"
UNSUPPORTED_BUNDLE_SCHEMAS = frozenset({
    "zero-foundry", "zerofoundry-managed-dataset-v1"})
SEQUENCE_EXPORT_RULES_VERSION = "sequence-export-v1"
SEQUENCE_DATA_FORMAT = "sequence-v1"
SEQUENCES_DIRECTORY = "sequences"
SEQUENCE_INDEX_PATH = "sequences/dataset.json"
SEQUENCE_V2_INDEX_PATH = "dataset.json"
SEQUENCE_V2_DATA_ROOT = "."
DECISIONS_PATH = "review/decisions.jsonl"
SEQUENCE_ID_PATTERN = re.compile(r"^sequence_[a-f0-9]{24}$")
SEQUENCE_PATH_PATTERN = re.compile(
    r"^video_[a-f0-9]{64}/clip_[a-f0-9]{24}$")
SEQUENCE_V2_PATH_PATTERN = re.compile(
    r"^video_[a-f0-9]{64}/sequence_[a-f0-9]{24}$")
SEQUENCE_V2_DIRECTORY_PATTERN = re.compile(
    r"^video_[a-f0-9]{64}/sequence_[a-f0-9]{24}/")
SEQUENCE_FILE_NAMES = {
    "depth": "depth.npy",
    "trajectory": "trajectory.npz",
    "timestamps": "timestamps.npy",
    "meta": "meta.json",
    "record": "record.json",
}
SEQUENCE_OPTIONAL_FILE_NAMES = {"rgb": "rgb.npy"}
WINDOW_POLICY_KEYS = {
    "history_seconds", "frame_offsets_seconds", "pts_tolerance_seconds",
    "history_min_points",
}
SCHEMA_DIRECTORY = Path(__file__).resolve().parents[3] / "schemas"
SEQUENCE_INDEX_SCHEMA_PATH = SCHEMA_DIRECTORY / "sequence_index.schema.json"
SEQUENCE_BUNDLE_SCHEMA_PATH = SCHEMA_DIRECTORY / "sequence_bundle.schema.json"
SEQUENCE_INDEX_V2_SCHEMA_PATH = SCHEMA_DIRECTORY / "sequence_index_v2.schema.json"
SEQUENCE_BUNDLE_V2_SCHEMA_PATH = SCHEMA_DIRECTORY / "sequence_bundle_v2.schema.json"
REMOTE_URI_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
WINDOWS_ABSOLUTE_PATTERN = re.compile(r"^[A-Za-z]:[\\/]")
SCHEMA_CACHE = {}


def contract_schema(path):
    if path not in SCHEMA_CACHE:
        SCHEMA_CACHE[path] = read_json(path)
    return SCHEMA_CACHE[path]


def sequence_relative_parts(relative_path, error_prefix):
    """Reject empty, absolute, remote and parent paths for manifest entries."""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError(error_prefix + "_path_empty")
    if REMOTE_URI_PATTERN.match(relative_path) or relative_path.lower().startswith("file:"):
        raise ValueError(error_prefix + "_path_remote_uri")
    if WINDOWS_ABSOLUTE_PATTERN.match(relative_path):
        raise ValueError(error_prefix + "_path_absolute")
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError(error_prefix + "_path_absolute")
    if ".." in path.parts:
        raise ValueError(error_prefix + "_path_parent_reference")
    if not path.parts:
        raise ValueError(error_prefix + "_path_empty")
    return path.parts


def build_source_rows(inputs):
    """Group inputs by content identity; every path alias is retained."""
    groups = {}
    for item in inputs:
        value = item.get("sha256")
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("invalid_source_sha256")
        paths = []
        path = item.get("path")
        if isinstance(path, str) and path:
            paths.append(path)
        for alias in item.get("aliases") or []:
            if isinstance(alias, str) and alias and alias not in paths:
                paths.append(alias)
        if not paths:
            raise ValueError("invalid_source_path")
        row = groups.setdefault(value, {"video_id": value, "sha256": value,
                                        "aliases": [], "input_ids": []})
        for candidate in paths:
            if candidate not in row["aliases"]:
                row["aliases"].append(candidate)
        sample_id = item.get("sample_id")
        if isinstance(sample_id, str) and sample_id not in row["input_ids"]:
            row["input_ids"].append(sample_id)
    return [groups[key] for key in sorted(groups)]


def build_sequence_identity(source_sha256, source_frame_range,
                            analysis_window_id, coordinate_domain):
    """Content-derived identity: source, half-open range, window and domain."""
    if not isinstance(source_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", source_sha256):
        raise ValueError("invalid_source_sha256")
    if (not isinstance(source_frame_range, (list, tuple))
            or len(source_frame_range) != 2
            or any(isinstance(value, bool) or not isinstance(value, int)
                   for value in source_frame_range)
            or source_frame_range[0] < 0
            or source_frame_range[1] <= source_frame_range[0]):
        raise ValueError("invalid_clip_interval")
    if not isinstance(analysis_window_id, str) or not analysis_window_id:
        raise ValueError("invalid_analysis_window_id")
    if not isinstance(coordinate_domain, str) or not coordinate_domain:
        raise ValueError("invalid_coordinate_domain")
    payload = {
        "rules_version": SEQUENCE_EXPORT_RULES_VERSION,
        "source_sha256": source_sha256,
        "source_frame_range": [int(source_frame_range[0]),
                               int(source_frame_range[1])],
        "analysis_window_id": analysis_window_id,
        "coordinate_domain": coordinate_domain,
    }
    short = digest(payload)[:24]
    sequence_id = "sequence_" + short
    return {
        "sequence_id": sequence_id,
        "relative_path": source_sequence_path(source_sha256, sequence_id),
        "rules_version": SEQUENCE_EXPORT_RULES_VERSION,
    }


def source_directory(video_id):
    """Return the root-relative directory owned by one source video."""
    if not isinstance(video_id, str) or not re.fullmatch(
            r"[0-9a-f]{64}", video_id):
        raise ValueError("invalid_source_sha256")
    return "video_" + video_id


def source_sequence_path(video_id, sequence_id):
    """Return ``video_<sha>/sequence_<24hex>`` for one source sequence."""
    directory = source_directory(video_id)
    if not isinstance(sequence_id, str) \
            or not SEQUENCE_ID_PATTERN.fullmatch(sequence_id):
        raise ValueError("invalid_sequence_id")
    return directory + "/sequence_" + sequence_id[len("sequence_"):]


def resolve_sequence_layout(manifest):
    """Normalize a v1/v2 package manifest to its index path and data root."""
    schema = manifest.get("schema_version") if isinstance(manifest, dict) else None
    if schema == SEQUENCE_BUNDLE_SCHEMA_VERSION:
        return {"version": 1, "index_path": SEQUENCE_INDEX_PATH,
                "data_root": SEQUENCES_DIRECTORY, "source_scoped": False}
    if schema == SEQUENCE_BUNDLE_SCHEMA_VERSION_V2:
        return {"version": 2, "index_path": SEQUENCE_V2_INDEX_PATH,
                "data_root": SEQUENCE_V2_DATA_ROOT, "source_scoped": True}
    raise ValueError("unknown_manifest_schema")


def build_sequence_dataset_identity(batch, policy):
    """Dataset identity: format, rules, layout, batch and export policy."""
    policy = dict(policy or {})
    identity_policy = {key: value for key, value in policy.items()
                       if key not in WINDOW_POLICY_KEYS
                       and key not in {"dataset_id", "data_format"}}
    payload = {
        "schema_version": SEQUENCE_BUNDLE_SCHEMA_VERSION,
        "source_layout_version": SOURCE_LAYOUT_VERSION,
        "data_format": SEQUENCE_DATA_FORMAT,
        "export_rules_version": SEQUENCE_EXPORT_RULES_VERSION,
        "batch": batch or {},
        "policy": identity_policy,
    }
    return {"dataset_id": "dataset_" + digest(payload)[:24],
            "identity": payload}


def reject_schema(schema_path, payload, code):
    try:
        jsonschema.Draft202012Validator(
            contract_schema(schema_path)).validate(payload)
    except jsonschema.ValidationError as error:
        raise ValueError(code + ": " + error.message) from None


def validate_sequence_index(payload):
    """Validate a sequence index against its declared schema version."""
    if not isinstance(payload, dict):
        raise ValueError("sequence_index_invalid")
    schema = payload.get("schema_version")
    if schema == SEQUENCE_INDEX_SCHEMA_VERSION:
        validate_sequence_index_v1(payload)
    elif schema == SEQUENCE_INDEX_SCHEMA_VERSION_V2:
        validate_sequence_index_v2(payload)
    else:
        raise ValueError("sequence_index_invalid")


def validate_sequence_index_v1(payload):
    """Validate the v1 index, its two-level ownership and counts."""
    if not isinstance(payload, dict):
        raise ValueError("sequence_index_invalid")
    reject_schema(SEQUENCE_INDEX_SCHEMA_PATH, payload,
                  "sequence_index_invalid")

    source_ids = set()
    for source in payload["sources"]:
        video_id = source["video_id"]
        if video_id in source_ids:
            raise ValueError("sequence_index_duplicate_source: " + video_id)
        source_ids.add(video_id)
        if source["sha256"] != video_id:
            raise ValueError("sequence_index_source_sha_mismatch: " + video_id)

    sequence_ids, relative_paths, declared = set(), set(), set()
    frames = 0
    for row in payload["sequences"]:
        sequence_id = row["sequence_id"]
        if sequence_id in sequence_ids:
            raise ValueError("sequence_index_duplicate_sequence: " + sequence_id)
        sequence_ids.add(sequence_id)
        if not SEQUENCE_ID_PATTERN.fullmatch(sequence_id):
            raise ValueError("sequence_index_invalid_sequence_id: "
                             + sequence_id)
        video_id = row["video_id"]
        if video_id not in source_ids:
            raise ValueError("sequence_index_unknown_video: " + video_id)
        short = sequence_id[len("sequence_"):]
        expected = "video_%s/clip_%s" % (video_id, short)
        if row["relative_path"] != expected \
                or not SEQUENCE_PATH_PATTERN.fullmatch(row["relative_path"]):
            raise ValueError("sequence_index_path_mismatch: " + sequence_id)
        if row["relative_path"] in relative_paths:
            raise ValueError("sequence_index_duplicate_path: "
                             + row["relative_path"])
        relative_paths.add(row["relative_path"])
        start, end = row["source_frame_range"]
        if end - start != row["frames"]:
            raise ValueError("sequence_index_range_mismatch: " + sequence_id)
        files = row["files"]
        expected_names = dict(SEQUENCE_FILE_NAMES)
        if row["record_color"]:
            expected_names.update(SEQUENCE_OPTIONAL_FILE_NAMES)
        if set(files) != set(expected_names):
            raise ValueError("sequence_index_file_set_mismatch: " + sequence_id)
        for kind, name in expected_names.items():
            relative = row["relative_path"] + "/" + name
            if files.get(kind) != relative:
                raise ValueError(
                    "sequence_index_file_path_mismatch: " + sequence_id)
            declared.add(relative)
        frames += row["frames"]

    seen = set()
    for row in payload["files"]:
        path = row["path"]
        sequence_relative_parts(path, "sequence_index")
        if path in seen:
            raise ValueError("sequence_index_duplicate_file: " + path)
        seen.add(path)
    if SEQUENCE_INDEX_PATH in seen:
        raise ValueError("sequence_index_lists_itself")
    orphaned = seen - declared
    if orphaned:
        raise ValueError("sequence_index_inventory_orphan_file: "
                         + sorted(orphaned)[0])
    missing = declared - seen
    if missing:
        raise ValueError("sequence_index_inventory_missing_file: "
                         + sorted(missing)[0])

    counts = payload["counts"]
    expected_inputs = sum(len(source["aliases"])
                          for source in payload["sources"])
    if (counts["videos"] != len(payload["sources"])
            or counts["sequences"] != len(payload["sequences"])
            or counts["frames"] != frames
            or counts["inputs"] != expected_inputs):
        raise ValueError("sequence_index_counts_mismatch")


def validate_sequence_index_v2(payload):
    """Validate a source-scoped v2 index and per-source counts."""
    reject_schema(SEQUENCE_INDEX_V2_SCHEMA_PATH, payload,
                  "sequence_index_invalid")

    source_ids = set()
    for source in payload["sources"]:
        video_id = source["video_id"]
        if video_id in source_ids:
            raise ValueError("sequence_index_duplicate_source: " + video_id)
        source_ids.add(video_id)
        if source["sha256"] != video_id:
            raise ValueError("sequence_index_source_sha_mismatch: " + video_id)
        directory = source_directory(video_id)
        if source["source_path"] != directory + "/source.json":
            raise ValueError("sequence_index_source_path_mismatch: "
                             + video_id)
        if source["review_path"] != directory + "/review/index.html":
            raise ValueError("sequence_index_review_path_mismatch: "
                             + video_id)
        reports = source["reports"]
        if reports["summary"] != directory + "/reports/summary.json":
            raise ValueError("sequence_index_source_report_path_mismatch: "
                             + video_id)
        for path in reports["stages"]:
            sequence_relative_parts(path, "sequence_index")
            if not path.startswith(directory + "/reports/stages/") \
                    or not path.endswith(".json"):
                raise ValueError(
                    "sequence_index_source_report_path_mismatch: " + video_id)

    sequence_ids, relative_paths, declared = set(), set(), set()
    frames_by_video = {video_id: 0 for video_id in source_ids}
    sequences_by_video = {video_id: 0 for video_id in source_ids}
    frames = 0
    for row in payload["sequences"]:
        sequence_id = row["sequence_id"]
        if sequence_id in sequence_ids:
            raise ValueError("sequence_index_duplicate_sequence: "
                             + sequence_id)
        sequence_ids.add(sequence_id)
        if not SEQUENCE_ID_PATTERN.fullmatch(sequence_id):
            raise ValueError("sequence_index_invalid_sequence_id: "
                             + sequence_id)
        video_id = row["video_id"]
        if video_id not in source_ids:
            raise ValueError("sequence_index_unknown_video: " + video_id)
        expected = source_sequence_path(video_id, sequence_id)
        if row["relative_path"] != expected \
                or not SEQUENCE_V2_PATH_PATTERN.fullmatch(
                    row["relative_path"]):
            raise ValueError("sequence_index_path_mismatch: " + sequence_id)
        if row["relative_path"] in relative_paths:
            raise ValueError("sequence_index_duplicate_path: "
                             + row["relative_path"])
        relative_paths.add(row["relative_path"])
        start, end = row["source_frame_range"]
        if end - start != row["frames"]:
            raise ValueError("sequence_index_range_mismatch: " + sequence_id)
        files = row["files"]
        expected_names = dict(SEQUENCE_FILE_NAMES)
        if row["record_color"]:
            expected_names.update(SEQUENCE_OPTIONAL_FILE_NAMES)
        if set(files) != set(expected_names):
            raise ValueError("sequence_index_file_set_mismatch: "
                             + sequence_id)
        for kind, name in expected_names.items():
            relative = row["relative_path"] + "/" + name
            if files.get(kind) != relative:
                raise ValueError(
                    "sequence_index_file_path_mismatch: " + sequence_id)
            declared.add(relative)
        frames += row["frames"]
        frames_by_video[video_id] += row["frames"]
        sequences_by_video[video_id] += 1

    for source in payload["sources"]:
        counts = source["counts"]
        video_id = source["video_id"]
        if (counts["sequences"] != sequences_by_video[video_id]
                or counts["frames"] != frames_by_video[video_id]):
            raise ValueError("sequence_index_source_counts_mismatch: "
                             + video_id)

    seen = set()
    for row in payload["files"]:
        path = row["path"]
        sequence_relative_parts(path, "sequence_index")
        if path in seen:
            raise ValueError("sequence_index_duplicate_file: " + path)
        seen.add(path)
    if SEQUENCE_V2_INDEX_PATH in seen:
        raise ValueError("sequence_index_lists_itself")
    orphaned = seen - declared
    if orphaned:
        raise ValueError("sequence_index_inventory_orphan_file: "
                         + sorted(orphaned)[0])
    missing = declared - seen
    if missing:
        raise ValueError("sequence_index_inventory_missing_file: "
                         + sorted(missing)[0])

    counts = payload["counts"]
    expected_inputs = sum(len(source["aliases"])
                          for source in payload["sources"])
    if (counts["videos"] != len(payload["sources"])
            or counts["sequences"] != len(payload["sequences"])
            or counts["frames"] != frames
            or counts["inputs"] != expected_inputs):
        raise ValueError("sequence_index_counts_mismatch")


def validate_sequence_bundle_manifest(payload):
    """Validate a sequence root manifest against its declared schema."""
    if not isinstance(payload, dict):
        raise ValueError("sequence_bundle_invalid")
    schema = payload.get("schema_version")
    if schema == SEQUENCE_BUNDLE_SCHEMA_VERSION:
        validate_sequence_bundle_manifest_v1(payload)
    elif schema == SEQUENCE_BUNDLE_SCHEMA_VERSION_V2:
        validate_sequence_bundle_manifest_v2(payload)
    else:
        raise ValueError("sequence_bundle_invalid")


def validate_sequence_bundle_manifest_v1(payload):
    """Validate the v1 root manifest: it must not duplicate data inventories."""
    if not isinstance(payload, dict):
        raise ValueError("sequence_bundle_invalid")
    reject_schema(SEQUENCE_BUNDLE_SCHEMA_PATH, payload,
                  "sequence_bundle_invalid")

    data = payload["data"]
    if data["kind"] != "sequence":
        raise ValueError("sequence_bundle_data_kind")
    sequence_relative_parts(data["manifest"], "sequence_bundle")

    files = payload["files"]
    seen = set()
    for row in files:
        path = row["path"]
        sequence_relative_parts(path, "sequence_bundle")
        if path in seen:
            raise ValueError("sequence_bundle_duplicate_file: " + path)
        seen.add(path)
        if path == "manifest.json":
            raise ValueError("sequence_bundle_lists_itself")
        if path == "review/decisions.jsonl" or path.endswith(".lock"):
            raise ValueError("sequence_bundle_lists_mutable_file: " + path)
        if path.startswith(SEQUENCES_DIRECTORY + "/"):
            raise ValueError("sequence_bundle_duplicates_index_inventory: "
                             + path)
    referenced = [payload["reports"]["summary"]]
    referenced += list(payload["reports"]["stages"])
    referenced += [payload["review"]["index"]]
    referenced += list(payload["review"]["assets"])
    for path in referenced:
        sequence_relative_parts(path, "sequence_bundle")
        if path not in seen:
            raise ValueError("sequence_bundle_reference_not_in_inventory: "
                             + path)
    if (payload["counts"]["sequences"] > 0) != payload["sequence_available"]:
        raise ValueError("sequence_bundle_availability_counts_mismatch")


def validate_sequence_bundle_manifest_v2(payload):
    """Validate a v2 root manifest: root-owned files never own sequence data."""
    reject_schema(SEQUENCE_BUNDLE_V2_SCHEMA_PATH, payload,
                  "sequence_bundle_invalid")
    data = payload["data"]
    if data["kind"] != "sequence":
        raise ValueError("sequence_bundle_data_kind")
    if data["manifest"] != SEQUENCE_V2_INDEX_PATH:
        raise ValueError("sequence_bundle_index_path_invalid")
    sequence_relative_parts(data["manifest"], "sequence_bundle")

    files = payload["files"]
    seen = set()
    for row in files:
        path = row["path"]
        sequence_relative_parts(path, "sequence_bundle")
        if path in seen:
            raise ValueError("sequence_bundle_duplicate_file: " + path)
        seen.add(path)
        if path == "manifest.json":
            raise ValueError("sequence_bundle_lists_itself")
        if path == SEQUENCE_V2_INDEX_PATH:
            raise ValueError("sequence_bundle_lists_own_index")
        if path.endswith("/decisions.jsonl") or path.endswith(".lock"):
            raise ValueError("sequence_bundle_lists_mutable_file: " + path)
        if path.startswith(SEQUENCES_DIRECTORY + "/") \
                or SEQUENCE_V2_DIRECTORY_PATTERN.match(path):
            raise ValueError("sequence_bundle_duplicates_index_inventory: "
                             + path)
    referenced = [payload["reports"]["summary"],
                  payload["reports"]["duplicates"]]
    referenced += list(payload["reports"].get("stages") or [])
    referenced += [payload["review"]["index"]]
    referenced += list(payload["review"]["assets"])
    for path in referenced:
        sequence_relative_parts(path, "sequence_bundle")
        if path not in seen:
            raise ValueError("sequence_bundle_reference_not_in_inventory: "
                             + path)
    if (payload["counts"]["sequences"] > 0) != payload["sequence_available"]:
        raise ValueError("sequence_bundle_availability_counts_mismatch")
