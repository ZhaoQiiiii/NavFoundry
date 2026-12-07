#!/usr/bin/env python3
"""Summarize and validate a finalized per-target npy sample."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SAMPLE_SCHEMA = "zero-foundry/sample-v1"


def _load(path, errors, required=True):
    if not path.is_file():
        if required:
            errors.append("missing %s" % path.name)
        return None
    try:
        return np.load(path, mmap_mode="r")
    except (OSError, ValueError) as exc:
        errors.append("invalid %s: %s" % (path.name, exc))
        return None


def _check_array(array, name, errors, ndim, dtype, last=None):
    if array.ndim != ndim:
        errors.append("%s must have %d dimensions" % (name, ndim))
        return False
    if last is not None and array.shape[-1] != last:
        errors.append("%s must end with %d" % (name, last))
        return False
    if array.dtype != dtype:
        errors.append("%s dtype must be %s" % (name, np.dtype(dtype).name))
        return False
    return True


def summarize_sample(directory):
    directory = Path(directory)
    errors = []

    state = _load(directory / "state.npy", errors)
    quat = _load(directory / "quat.npy", errors)
    timestamps = _load(directory / "timestamps.npy", errors)
    rgb = _load(directory / "rgb.npy", errors, required=False)
    depth = _load(directory / "depth.npy", errors, required=False)
    if rgb is not None and rgb.size == 0:
        rgb = None
    if depth is not None and depth.size == 0:
        depth = None

    if state is not None and not _check_array(
            state, "state.npy", errors, 2, np.float32, last=12):
        state = None
    if quat is not None and not _check_array(
            quat, "quat.npy", errors, 2, np.float32, last=4):
        quat = None
    if timestamps is not None and not _check_array(
            timestamps, "timestamps.npy", errors, 1, np.float64):
        timestamps = None
    if rgb is not None and not _check_array(
            rgb, "rgb.npy", errors, 4, np.uint8, last=3):
        rgb = None
    if depth is not None and not _check_array(
            depth, "depth.npy", errors, 3, np.uint16):
        depth = None

    source = state if state is not None else quat
    if source is None:
        source = timestamps
    frames = int(source.shape[0]) if source is not None else 0

    for name, array in (("state", state), ("quat", quat),
                        ("timestamps", timestamps), ("rgb", rgb),
                        ("depth", depth)):
        if array is not None and int(array.shape[0]) != frames:
            errors.append("%s frame count %d != %d"
                          % (name, int(array.shape[0]), frames))

    height = 0
    width = 0
    if rgb is not None:
        height, width = int(rgb.shape[1]), int(rgb.shape[2])
    if depth is not None:
        depth_height, depth_width = int(depth.shape[1]), int(depth.shape[2])
        if rgb is not None and (depth_height, depth_width) != (height, width):
            errors.append("rgb and depth sizes differ")
        if rgb is None:
            height, width = depth_height, depth_width

    if rgb is None and depth is None:
        errors.append("missing image modality")
    if frames < 1:
        errors.append("sample has no frames")

    if timestamps is not None and frames > 0:
        if not bool(np.all(np.isfinite(timestamps))):
            errors.append("timestamps must be finite")
        elif frames > 1 and not bool(np.all(np.diff(timestamps) > 0)):
            errors.append("timestamps must be strictly increasing")
    if state is not None and not bool(np.all(np.isfinite(state))):
        errors.append("state must be finite")
    if quat is not None:
        if not bool(np.all(np.isfinite(quat))):
            errors.append("quat must be finite")
        elif frames > 0 and not bool(
                np.all(np.linalg.norm(quat, axis=1) > 0)):
            errors.append("quat must be non-zero")

    return {
        "schema": SAMPLE_SCHEMA,
        "frames": frames,
        "rgb_frames": frames if rgb is not None else 0,
        "depth_frames": frames if depth is not None else 0,
        "height": height,
        "width": width,
        "record_color": rgb is not None,
        "record_depth": depth is not None,
        "valid": not errors,
        "errors": errors,
    }


def shell_exports(summary):
    lines = [
        "FRAMES=%d" % summary["frames"],
        "RGB_FRAMES=%d" % summary["rgb_frames"],
        "DEPTH_FRAMES=%d" % summary["depth_frames"],
        "HEIGHT=%d" % summary["height"],
        "WIDTH=%d" % summary["width"],
        "SAMPLE_VALID=%d" % (1 if summary["valid"] else 0),
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shell", metavar="DIR")
    parser.add_argument("directory", nargs="?")
    args = parser.parse_args(argv)
    directory = args.shell or args.directory
    if not directory:
        parser.error("--shell DIR is required")
    summary = summarize_sample(Path(directory))
    if args.shell:
        print(shell_exports(summary))
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
