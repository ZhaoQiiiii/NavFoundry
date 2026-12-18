"""Sequence dataset/index contracts, identities and payload validation.

The sequence index owns the source/sequence manifest and records; each record
owns its own data files. Validation is payload only and never imports the
writer, models or the workflow.
"""

import math
import re
from pathlib import Path

from video2data.core.shared.storage.local import digest

SEQUENCE_RECORD_SCHEMA_VERSION = "sequence"
# Alias of shared.sequence_export.DATASET_INDEX_SCHEMA; kept local so this
# contract module imports with only ``pipelines`` on PYTHONPATH.
SEQUENCE_INDEX_SCHEMA_VERSION = "sequence"
SOURCE_LAYOUT_VERSION = "source-layout"
SEQUENCE_EXPORT_RULES_VERSION = "sequence-export"
SEQUENCE_DATA_FORMAT = "sequence"
SEQUENCE_INDEX_PATH = "dataset.json"
SEQUENCE_REVIEW_PAGE_FILENAME = "review.html"
SEQUENCE_ID_PATTERN = re.compile(r"^sequence_[a-f0-9]{24}$")
SEQUENCE_PATH_PATTERN = re.compile(
    r"^video_[a-f0-9]{64}/sequence_[a-f0-9]{24}$")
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
SCHEMA_DIRECTORY = Path(__file__).resolve().parents[1] / "schemas"
SOURCE_INDEX_FIELDS = {"source_id", "video_id", "split", "origin_name",
                       "metadata"}
SEQUENCE_INDEX_FIELDS = {
    "sequence_id", "source_id", "video_id", "relative_path", "split",
    "source_frame_range", "frames", "record_color",
}
SOURCE_SPLITS = {"train", "validation", "test"}
SOURCE_METADATA_FIELDS = {"title", "width", "height", "fps"}
SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")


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


def build_sequence_dataset_identity(batch, policy):
    """Dataset identity: format, rules, layout, batch and export policy."""
    policy = dict(policy or {})
    identity_policy = {key: value for key, value in policy.items()
                       if key not in WINDOW_POLICY_KEYS
                       and key not in {"dataset_id", "data_format",
                                       "output_profile"}}
    payload = {
        "schema_version": SEQUENCE_INDEX_SCHEMA_VERSION,
        "source_layout_version": SOURCE_LAYOUT_VERSION,
        "data_format": SEQUENCE_DATA_FORMAT,
        "export_rules_version": SEQUENCE_EXPORT_RULES_VERSION,
        "batch": batch or {},
        "policy": identity_policy,
    }
    return {"dataset_id": "dataset_" + digest(payload)[:24],
            "identity": payload}


def validate_source_metadata(metadata):
    if not isinstance(metadata, dict):
        raise ValueError("sequence_index_invalid: metadata must be an object")
    extra = set(metadata) - SOURCE_METADATA_FIELDS
    if extra:
        raise ValueError("sequence_index_invalid: metadata fields unknown: "
                         + ", ".join(sorted(extra)))
    if "title" in metadata and not isinstance(metadata["title"], str):
        raise ValueError("sequence_index_invalid: metadata.title must be a string")
    for key in ("width", "height"):
        if key in metadata:
            value = metadata[key]
            if (isinstance(value, bool) or not isinstance(value, int)
                    or value < 1):
                raise ValueError(
                    "sequence_index_invalid: metadata.%s must be a positive integer"
                    % key)
    if "fps" in metadata:
        value = metadata["fps"]
        if (isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or value <= 0):
            raise ValueError(
                "sequence_index_invalid: metadata.fps must be positive")


def validate_source_row(source):
    if not isinstance(source, dict):
        raise ValueError("sequence_index_invalid: source row must be an object")
    extra = set(source) - SOURCE_INDEX_FIELDS
    if extra:
        raise ValueError("sequence_index_invalid: source fields unknown: "
                         + ", ".join(sorted(extra)))
    for key in ("source_id", "video_id", "split"):
        if key not in source:
            raise ValueError("sequence_index_invalid: source missing " + key)
    video_id = source["video_id"]
    if not isinstance(video_id, str) or not SHA256_PATTERN.fullmatch(video_id):
        raise ValueError(
            "sequence_index_invalid: source video_id must be a SHA-256")
    if source["source_id"] != video_id:
        raise ValueError(
            "sequence_index_invalid: source_id must equal video_id")
    if (not isinstance(source["split"], str)
            or source["split"] not in SOURCE_SPLITS):
        raise ValueError(
            "sequence_index_invalid: source split must be train, validation, or test")
    if "origin_name" in source and (
            not isinstance(source["origin_name"], str)
            or not source["origin_name"]):
        raise ValueError(
            "sequence_index_invalid: source origin_name must be a non-empty string")
    if "metadata" in source:
        validate_source_metadata(source["metadata"])


def validate_sequence_row(row):
    if not isinstance(row, dict):
        raise ValueError("sequence_index_invalid: sequence row must be an object")
    extra = set(row) - SEQUENCE_INDEX_FIELDS
    if extra:
        raise ValueError("sequence_index_invalid: sequence fields unknown: "
                         + ", ".join(sorted(extra)))
    missing = SEQUENCE_INDEX_FIELDS - set(row)
    if missing:
        raise ValueError("sequence_index_invalid: sequence missing "
                         + ", ".join(sorted(missing)))
    sequence_id = row["sequence_id"]
    video_id = row["video_id"]
    if (not isinstance(sequence_id, str)
            or not SEQUENCE_ID_PATTERN.fullmatch(sequence_id)):
        raise ValueError(
            "sequence_index_invalid: sequence_id must match sequence_<24hex>")
    if not isinstance(video_id, str) or not SHA256_PATTERN.fullmatch(video_id):
        raise ValueError(
            "sequence_index_invalid: sequence video_id must be a SHA-256")
    if row["source_id"] != video_id:
        raise ValueError(
            "sequence_index_invalid: sequence source_id must equal video_id")
    if (not isinstance(row["split"], str)
            or row["split"] not in SOURCE_SPLITS):
        raise ValueError(
            "sequence_index_invalid: sequence split must be train, validation, or test")
    relative_path = row["relative_path"]
    expected = source_sequence_path(video_id, sequence_id)
    if not isinstance(relative_path, str) \
            or relative_path != expected \
            or not SEQUENCE_PATH_PATTERN.fullmatch(relative_path):
        raise ValueError("sequence_index_path_mismatch: " + sequence_id)
    frames = row["frames"]
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 2:
        raise ValueError("sequence_index_frames_invalid: " + sequence_id)
    source_range = row["source_frame_range"]
    if (not isinstance(source_range, list) or len(source_range) != 2
            or any(isinstance(value, bool) or not isinstance(value, int)
                   for value in source_range)
            or source_range[0] < 0 or source_range[1] < 1):
        raise ValueError(
            "sequence_index_invalid: source_frame_range must be [start, end)")
    if source_range[1] - source_range[0] != frames:
        raise ValueError("sequence_index_range_mismatch: " + sequence_id)
    if not isinstance(row["record_color"], bool):
        raise ValueError(
            "sequence_index_invalid: record_color must be a boolean")


def validate_sequence_index(payload):
    """Validate the video2data manifest against the shared + video contract."""
    from shared.sequence_export import validate_index as validate_shared_index
    validate_shared_index(payload)
    if payload.get("producer") != "video2data":
        raise ValueError(
            "sequence_index_invalid: producer must be video2data")
    for source in payload["sources"]:
        validate_source_row(source)
    for row in payload["sequences"]:
        validate_sequence_row(row)
