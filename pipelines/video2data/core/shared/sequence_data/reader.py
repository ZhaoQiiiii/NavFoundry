"""Public reader for scene samples and video sequences."""

from pathlib import Path

import numpy as np

from .contract import SAMPLE_SCHEMA, SEQUENCE_SCHEMA, inspect_sequence_directory


def validate_sequence(directory):
    """Return passed/errors/schema/frames; never raises for malformed data."""
    report = inspect_sequence_directory(Path(directory))
    return {
        "passed": not report["errors"],
        "errors": list(report["errors"]),
        "schema": report["schema"],
        "frames": report["frames"],
    }


def load_sequence(directory):
    """Load a complete sample/sequence or raise ValueError with all problems."""
    directory = Path(directory)
    report = inspect_sequence_directory(directory)
    if report["errors"]:
        raise ValueError(
            "invalid sequence %s: %s"
            % (directory, "; ".join(report["errors"])))
    return report["info"]


def read_depth_m(sequence, rows):
    """Read selected depth rows as float32 [B, H, W] metres (invalid = NaN)."""
    if not isinstance(sequence, dict):
        raise ValueError("sequence must be the dict returned by load_sequence")
    schema = sequence.get("schema")
    if schema not in (SAMPLE_SCHEMA, SEQUENCE_SCHEMA):
        raise ValueError("sequence has an unknown schema")
    depth_path = sequence.get("depth_path")
    if depth_path is None:
        raise ValueError("sequence has no depth_path")
    depth = np.load(depth_path, mmap_mode="r", allow_pickle=False)
    if depth.ndim != 3:
        raise ValueError("depth.npy must have 3 dimensions")
    frame_count = int(depth.shape[0])
    indices = []
    for row in rows:
        if isinstance(row, (bool, np.bool_)) \
                or not isinstance(row, (int, np.integer)):
            raise ValueError("depth row must be an integer: %r" % (row,))
        row = int(row)
        if row < 0 or row >= frame_count:
            raise ValueError("depth row %d outside [0, %d)"
                             % (row, frame_count))
        indices.append(row)
    height, width = int(depth.shape[1]), int(depth.shape[2])
    if not indices:
        return np.empty((0, height, width), dtype=np.float32)
    block = np.asarray(depth[indices])
    if schema == SAMPLE_SCHEMA:
        metres = block.astype(np.float32) * np.float32(0.001)
        metres[block == 0] = np.nan
        return metres
    metres = block.astype(np.float32, copy=False)
    if bool(np.any(np.isinf(metres))):
        raise ValueError("depth.npy must not contain Inf")
    if bool(np.any(np.isfinite(metres) & (metres <= 0))):
        raise ValueError("depth.npy valid values must be positive")
    return metres
