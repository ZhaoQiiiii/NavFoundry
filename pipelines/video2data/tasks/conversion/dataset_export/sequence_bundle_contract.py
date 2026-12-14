"""Sequence-v1 dataset/index contracts, identities and payload validation.

The root manifest owns only reports/review; the sequence index owns sequence
data and records; each record owns its own data files. Validation is payload
only and never imports the writer, models or the workflow.
"""

import re
from pathlib import Path

import jsonschema

from video2data.common.storage.local import digest
from video2data.tasks.conversion.dataset_export.managed_bundle_contract import (
    contract_schema,
    managed_relative_parts,
)

SEQUENCE_RECORD_SCHEMA_VERSION = "zero-foundry/sequence-v1"
SEQUENCE_INDEX_SCHEMA_VERSION = "zero-foundry/sequence-index-v1"
SEQUENCE_BUNDLE_SCHEMA_VERSION = "zero-foundry/sequence-dataset-v1"
SEQUENCE_EXPORT_RULES_VERSION = "sequence-export-v1"
SEQUENCE_DATA_FORMAT = "sequence-v1"
SEQUENCES_DIRECTORY = "sequences"
SEQUENCE_INDEX_PATH = "sequences/dataset.json"
SEQUENCE_ID_PATTERN = re.compile(r"^sequence_[a-f0-9]{24}$")
SEQUENCE_PATH_PATTERN = re.compile(
    r"^video_[a-f0-9]{64}/clip_[a-f0-9]{24}$")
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


def build_sequence_dataset_identity(batch, policy):
    """Dataset identity: format, rules, batch and non-window export policy."""
    policy = dict(policy or {})
    identity_policy = {key: value for key, value in policy.items()
                       if key not in WINDOW_POLICY_KEYS
                       and key not in {"dataset_id", "data_format"}}
    payload = {
        "schema_version": SEQUENCE_BUNDLE_SCHEMA_VERSION,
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
    """Validate the index, its two-level ownership and reconcilable counts."""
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
        managed_relative_parts(path, "sequence_index")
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


def validate_sequence_bundle_manifest(payload):
    """Validate the root manifest: it must not duplicate data inventories."""
    if not isinstance(payload, dict):
        raise ValueError("sequence_bundle_invalid")
    reject_schema(SEQUENCE_BUNDLE_SCHEMA_PATH, payload,
                  "sequence_bundle_invalid")

    data = payload["data"]
    if data["kind"] != "sequence":
        raise ValueError("sequence_bundle_data_kind")
    managed_relative_parts(data["manifest"], "sequence_bundle")

    files = payload["files"]
    seen = set()
    for row in files:
        path = row["path"]
        managed_relative_parts(path, "sequence_bundle")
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
        managed_relative_parts(path, "sequence_bundle")
        if path not in seen:
            raise ValueError("sequence_bundle_reference_not_in_inventory: "
                             + path)
    if (payload["counts"]["sequences"] > 0) != payload["sequence_available"]:
        raise ValueError("sequence_bundle_availability_counts_mismatch")
