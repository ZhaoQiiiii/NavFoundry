"""Unified dataset loader for scene2data and video2data sequences."""

import json
from pathlib import Path

import numpy as np

from .contract import SEQUENCE_SCHEMA
from .reader import load_sequence

DATASET_INDEX_FILENAME = "dataset.json"


def _read_record(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def manifest_relative_parts(relative_path):
    """Validate a manifest relative path and return its POSIX components."""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError(
            "invalid manifest: relative_path must be a non-empty string")
    if "\\" in relative_path or "\x00" in relative_path:
        raise ValueError(
            "invalid manifest: unsafe relative_path %r" % relative_path)
    if relative_path.startswith("/"):
        raise ValueError(
            "invalid manifest: absolute relative_path %r" % relative_path)
    parts = relative_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(
            "invalid manifest: unsafe relative_path %r" % relative_path)
    return parts


def manifest_sequence_directories(root):
    """Return manifest sequence directories, or None when no manifest exists."""
    root = Path(root)
    manifest_path = root / DATASET_INDEX_FILENAME
    if not manifest_path.exists():
        return None
    if not manifest_path.is_file():
        raise ValueError("invalid manifest: %s is not a file" % manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("invalid manifest: %s" % error) from error
    if not isinstance(manifest, dict):
        raise ValueError("invalid manifest: root must be an object")
    if manifest.get("schema") != SEQUENCE_SCHEMA:
        raise ValueError(
            "invalid manifest: schema must be %r" % SEQUENCE_SCHEMA)
    rows = manifest.get("sequences")
    if not isinstance(rows, list):
        raise ValueError("invalid manifest: sequences must be a list")
    root_resolved = root.resolve()
    directories = []
    seen_paths = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid manifest: sequence row must be an object")
        relative_path = row.get("relative_path")
        parts = manifest_relative_parts(relative_path)
        if relative_path in seen_paths:
            raise ValueError(
                "invalid manifest: duplicate relative_path %r" % relative_path)
        seen_paths.add(relative_path)
        directory = root.joinpath(*parts)
        if not directory.is_dir():
            raise ValueError(
                "invalid manifest: missing directory %r" % relative_path)
        try:
            directory.resolve().relative_to(root_resolved)
        except ValueError:
            raise ValueError(
                "invalid manifest: relative_path escapes root: %r"
                % relative_path) from None
        directories.append(directory)
    return directories


def discover_sequences(root):
    """Return sorted sequence directories with a published unified record."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError("dataset directory does not exist: %s" % root)
    manifest_directories = manifest_sequence_directories(root)
    if manifest_directories is not None:
        return sorted(
            manifest_directories,
            key=lambda path: path.relative_to(root).as_posix())
    directories = []
    for record_path in root.rglob("record.json"):
        record = _read_record(record_path)
        if record is None:
            continue
        if record.get("schema") != SEQUENCE_SCHEMA:
            continue
        if record.get("status") != "ok":
            continue
        directories.append(record_path.parent)
    return sorted(directories, key=lambda path: path.relative_to(root).as_posix())


class SequenceDataset:
    """NumPy-backed dataset yielding uniform sequence dictionaries."""

    def __init__(self, root, *, load_rgb=True):
        self.root = Path(root)
        self.load_rgb = bool(load_rgb)
        self.sequences = discover_sequences(self.root)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self.sequences):
            raise IndexError(index)
        directory = self.sequences[index]
        info = load_sequence(directory)
        record = json.loads(
            (directory / "record.json").read_text(encoding="utf-8"))
        depth = np.asarray(
            np.load(info["depth_path"], allow_pickle=False), dtype=np.float32)
        depth_valid = np.isfinite(depth) & (depth > 0)
        trajectory = info["trajectory"]
        rgb = None
        if self.load_rgb and info.get("rgb_path") is not None:
            rgb = np.load(info["rgb_path"], allow_pickle=False)
        return {
            "sequence_id": info["sequence_id"],
            "directory": info["directory"],
            "depth": depth,
            "depth_valid": depth_valid,
            "timestamps": info["timestamps"],
            "p": trajectory["p"],
            "q": trajectory["q"],
            "v": trajectory.get("v"),
            "a": trajectory.get("a"),
            "j": trajectory.get("j"),
            "intrinsics": trajectory.get("intrinsics"),
            "rgb": rgb,
            "meta": info["meta"],
            "record": record,
            "caption": info.get("caption"),
        }


def load_sequence_dataset(root, *, load_rgb=True):
    """Create a SequenceDataset over every published unified sequence."""
    return SequenceDataset(root, load_rgb=load_rgb)
