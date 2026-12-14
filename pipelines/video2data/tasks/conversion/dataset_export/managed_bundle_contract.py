"""Managed dataset contract: identity rules, manifest validation and safe paths.

The managed package is a frozen batch delivery. Root manifest owns the package
inventory and points at ``training/dataset.json`` by digest only; the training
manifest alone owns the training arrays, so the two inventories never overlap.
"""
import re
from pathlib import Path

import jsonschema

from video2data.common.storage.local import digest, read_json, safe_child

MANAGED_SCHEMA_VERSION = "zero-foundry"
TRAINING_SCHEMA_VERSION = "zerofoundry-phase1-training-v1"
MANIFEST_PATH = "manifest.json"
TRAINING_MANIFEST_PATH = "training/dataset.json"
DECISIONS_PATH = "review/decisions.jsonl"
TRAINING_ARRAYS = ("depth.npy", "samples.npz", "trajectory.npz", "color.npy")
SPLITS = ("train", "validation", "test")

SCHEMA_DIRECTORY = Path(__file__).resolve().parents[3] / "schemas"
MANAGED_SCHEMA_PATH = SCHEMA_DIRECTORY / "managed_bundle.schema.json"
TRAINING_SCHEMA_PATH = SCHEMA_DIRECTORY / "phase1_dataset.schema.json"
REMOTE_URI_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
WINDOWS_ABSOLUTE_PATTERN = re.compile(r"^[A-Za-z]:[\\/]")
SCHEMA_CACHE = {}


def contract_schema(path):
    if path not in SCHEMA_CACHE:
        SCHEMA_CACHE[path] = read_json(path)
    return SCHEMA_CACHE[path]


def managed_relative_parts(relative_path, error_prefix):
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


def resolve_managed_file(bundle_root, relative_path):
    """Resolve a package-relative path; escapes and symlinks are rejected."""
    managed_relative_parts(relative_path, "managed")
    return safe_child(bundle_root, relative_path)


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


def build_clip_identity(source, interval, policy):
    """Content-derived clip identity plus its package-relative directory."""
    sha = source.get("sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("invalid_source_sha256")
    start = interval.get("start_frame")
    end = interval.get("end_frame_exclusive")
    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        raise ValueError("invalid_clip_interval")
    window_id = interval.get("analysis_window_id")
    domain = interval.get("coordinate_domain") or interval.get("coordinate_domain_id")
    if not isinstance(window_id, str) or not window_id:
        raise ValueError("invalid_analysis_window_id")
    if not isinstance(domain, str) or not domain:
        raise ValueError("invalid_coordinate_domain")
    derivation_policy = {key: value for key, value in (policy or {}).items()
                         if key not in {"export_color", "output_profile",
                                        "data_format"}}
    clip_id = "clip_" + digest([sha, start, end, window_id, domain, derivation_policy])[:24]
    return {
        "video_id": sha,
        "clip_id": clip_id,
        "source_frame_range": [start, end],
        "analysis_window_id": window_id,
        "coordinate_domain": domain,
        "relative_path": f"training/clips/video_{sha}/{clip_id}",
    }


def build_dataset_identity(batch, policy):
    """Dataset identity covers batch inputs, code/models, export policy and failure state."""
    payload = {"schema_version": MANAGED_SCHEMA_VERSION, "batch": batch or {},
               "export_policy": policy or {}}
    return {"dataset_id": "dataset_" + digest(payload)[:24], "identity": payload}


def validate_managed_manifest(payload):
    """Validate the root manifest: inventory ownership, mutable exclusions, references."""
    if not isinstance(payload, dict):
        raise ValueError("managed_manifest_invalid")
    try:
        jsonschema.Draft202012Validator(contract_schema(MANAGED_SCHEMA_PATH)).validate(payload)
    except jsonschema.ValidationError as error:
        raise ValueError("managed_manifest_invalid: " + error.message) from None
    seen = set()
    for row in payload["files"]:
        path = row["path"]
        managed_relative_parts(path, "managed_manifest")
        if path == MANIFEST_PATH:
            raise ValueError("managed_manifest_lists_itself")
        if path == DECISIONS_PATH or path.endswith(".lock"):
            raise ValueError("managed_manifest_lists_mutable_review")
        if path == TRAINING_MANIFEST_PATH or path.startswith("training/"):
            raise ValueError("managed_manifest_duplicates_training_inventory")
        if path in seen:
            raise ValueError("managed_manifest_duplicate_file: " + path)
        seen.add(path)
    referenced = [payload["reports"]["summary"], payload["review"]["index"]]
    referenced += list(payload["reports"]["stages"])
    referenced += list(payload["review"]["assets"])
    for path in referenced:
        managed_relative_parts(path, "managed_manifest")
        if path not in seen:
            raise ValueError("managed_manifest_reference_not_in_inventory: " + path)


def validate_training_manifest(payload):
    """Validate the training manifest: it alone owns clip arrays and their inventory."""
    if not isinstance(payload, dict):
        raise ValueError("training_manifest_invalid")
    try:
        jsonschema.Draft202012Validator(contract_schema(TRAINING_SCHEMA_PATH)).validate(payload)
    except jsonschema.ValidationError as error:
        raise ValueError("training_manifest_invalid: " + error.message) from None
    sources = {}
    for source in payload["sources"]:
        video_id = source["video_id"]
        if video_id in sources:
            raise ValueError("training_manifest_duplicate_source: " + video_id)
        if source["sha256"] != video_id:
            raise ValueError("training_manifest_source_sha_mismatch: " + video_id)
        sources[video_id] = source
    declared = set()
    clip_ids = set()
    frames = windows = 0
    for clip in payload["clips"]:
        clip_id = clip["clip_id"]
        if clip_id in clip_ids:
            raise ValueError("training_manifest_duplicate_clip: " + clip_id)
        clip_ids.add(clip_id)
        video_id = clip["video_id"]
        if video_id not in sources:
            raise ValueError("training_manifest_unknown_video: " + video_id)
        expected_path = f"clips/video_{video_id}/{clip_id}"
        if clip["relative_path"] != expected_path:
            raise ValueError("training_manifest_clip_path_mismatch: " + clip_id)
        files = clip["files"]
        expected_names = {"depth": "depth.npy", "samples": "samples.npz",
                          "trajectory": "trajectory.npz"}
        if bool(payload["policy"].get("export_color")):
            expected_names["color"] = "color.npy"
        if set(files) != set(expected_names):
            raise ValueError("training_manifest_clip_file_set_mismatch: " + clip_id)
        for kind, name in expected_names.items():
            relative = files[kind]
            if relative != expected_path + "/" + name:
                raise ValueError("training_manifest_clip_file_path_mismatch: " + clip_id)
            declared.add(relative)
        frames += clip["frames"]
        windows += clip["windows"]
    seen = set()
    for row in payload["files"]:
        path = row["path"]
        managed_relative_parts(path, "training_manifest")
        if path == "dataset.json":
            raise ValueError("training_manifest_lists_itself")
        if path in seen:
            raise ValueError("training_manifest_duplicate_file: " + path)
        seen.add(path)
    orphaned = seen - declared
    if orphaned:
        raise ValueError("training_manifest_orphan_file: " + sorted(orphaned)[0])
    absent = declared - seen
    if absent:
        raise ValueError("training_manifest_missing_file: " + sorted(absent)[0])
    counts = payload["counts"]
    if counts["clips"] != len(payload["clips"]) or counts["samples"] != windows:
        raise ValueError("training_manifest_counts_mismatch")
    if counts["videos"] != len(sources):
        raise ValueError("training_manifest_counts_mismatch")
