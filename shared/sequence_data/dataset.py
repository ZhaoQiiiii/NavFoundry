"""Unified dataset loader for scene2data and video2data sequences."""

import json
from pathlib import Path

import numpy as np

from .contract import SEQUENCE_SCHEMA
from .reader import load_sequence


def _read_record(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def discover_sequences(root):
    """Return sorted sequence directories with a published unified record."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError("dataset directory does not exist: %s" % root)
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
        }


def load_sequence_dataset(root, *, load_rgb=True):
    """Create a SequenceDataset over every published unified sequence."""
    return SequenceDataset(root, load_rgb=load_rgb)
