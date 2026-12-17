#!/usr/bin/env python3
"""Summarize and validate a finalized unified sequence sample."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SEQUENCE_SCHEMA = "zero-foundry/sequence"
TRAJECTORY_FIELDS = {"p": 3, "v": 3, "a": 3, "j": 3, "q": 4}
META_FIELDS = {
    "depth_scale_m", "depth_invalid_value", "timestamps_unit",
    "time_sampling", "fps", "state_frame", "coordinate_domain",
    "pose_subject", "subject_axes", "reference_axes", "orientation_order",
    "orientation_semantics", "scale_status", "ground_truth_fields",
    "state_sources", "world_from_sequence", "camera",
}


class SampleAccessError(RuntimeError):
    pass


def _load_array(path, errors, required=True):
    if not path.is_file():
        if required:
            errors.append("missing %s" % path.name)
        return None
    try:
        return np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception as exc:
        errors.append("invalid %s: %s" % (path.name, exc))
        return None


def _load_json(path, name, errors, required=True):
    if not path.is_file():
        if required:
            errors.append("missing %s" % name)
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append("invalid %s: %s" % (name, exc))
        return None
    if not isinstance(payload, dict):
        errors.append("%s must be an object" % name)
        return None
    return payload


def _load_trajectory(path, errors):
    if not path.is_file():
        errors.append("missing trajectory.npz")
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(TRAJECTORY_FIELDS):
                errors.append(
                    "trajectory.npz fields must be exactly p/v/a/j/q")
                return None
            return {key: np.array(data[key]) for key in TRAJECTORY_FIELDS}
    except Exception as exc:
        errors.append("invalid trajectory.npz: %s" % exc)
        return None


def _finite_values(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(number) for number in numbers):
        return None
    return numbers


def _is_number(value):
    return (not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _measured_fps(timestamps):
    if len(timestamps) < 2:
        return None
    diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return None
    return float(1.0 / np.median(diffs))


def _validate_camera(camera, depth, height, width, errors):
    if not isinstance(camera, dict):
        errors.append("meta camera must be an object")
        return
    frame_id = camera.get("frame_id")
    if not isinstance(frame_id, str) or not frame_id.strip():
        errors.append("camera frame_id must be a non-empty string")
    for key, length in (("K", 9), ("D", 5), ("R", 9), ("P", 12)):
        values = camera.get(key)
        if not isinstance(values, (list, tuple)) or len(values) != length \
                or _finite_values(values, length) is None:
            errors.append("camera %s must be %d finite values" % (key, length))
    intrinsics = camera.get("K")
    if _finite_values(intrinsics, 9) is not None:
        if float(intrinsics[0]) <= 0.0 or float(intrinsics[4]) <= 0.0:
            errors.append("camera focal length must be positive")
    camera_width = camera.get("width")
    camera_height = camera.get("height")
    if not _positive_int(camera_width) or not _positive_int(camera_height):
        errors.append("camera width/height must be positive integers")
    elif depth is not None and (camera_width, camera_height) != (width, height):
        errors.append(
            "camera size %sx%s != depth %sx%s"
            % (camera_width, camera_height, width, height))
    if _finite_values(camera.get("K"), 9) is not None \
            and camera.get("intrinsics_source") != "meta_camera":
        errors.append("camera intrinsics_source must be meta_camera")
    if camera.get("intrinsics_source") not in {
            "trajectory", "meta_camera", "unavailable"}:
        errors.append("camera intrinsics_source is invalid")
    if camera.get("body_extrinsics") is not None:
        errors.append("camera body_extrinsics must be null")
    if "pitch_deg" in camera and not _is_number(camera.get("pitch_deg")):
        errors.append("camera pitch_deg must be a finite number")
    if "pitch_source" in camera:
        source = camera.get("pitch_source")
        if not isinstance(source, str) or not source.strip():
            errors.append("camera pitch_source must be a non-empty string")


def _validate_world_from_sequence(matrix, errors):
    if not isinstance(matrix, list) or len(matrix) != 4 \
            or any(not isinstance(row, list) or len(row) != 4
                   for row in matrix):
        errors.append("meta world_from_sequence must be a 4x4 matrix")
        return
    try:
        values = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError):
        errors.append("meta world_from_sequence must be numeric")
        return
    if not bool(np.all(np.isfinite(values))):
        errors.append("meta world_from_sequence must be finite")
        return
    rotation = values[:3, :3]
    if (not bool(np.allclose(rotation.T @ rotation, np.eye(3),
                             atol=1e-3, rtol=0))
            or not bool(np.allclose(np.linalg.det(rotation), 1.0,
                                    atol=1e-3, rtol=0))):
        errors.append("meta world_from_sequence rotation must be rigid")
    if not bool(np.allclose(values[3], [0.0, 0.0, 0.0, 1.0],
                            atol=1e-6, rtol=0)):
        errors.append("meta world_from_sequence last row must be [0,0,0,1]")


def _validate_meta(meta, timestamps, frames, depth, height, width, errors):
    if set(meta) != META_FIELDS:
        errors.append(
            "meta.json fields must be exactly %s"
            % "/".join(sorted(META_FIELDS)))
        return
    scale = meta.get("depth_scale_m")
    if not _is_number(scale) or not math.isclose(
            float(scale), 1.0, rel_tol=0.0, abs_tol=1e-12):
        errors.append("meta depth_scale_m must be 1.0")
    if meta.get("depth_invalid_value") != "nan":
        errors.append('meta depth_invalid_value must be "nan"')
    if meta.get("timestamps_unit") != "seconds":
        errors.append("meta timestamps_unit must be seconds")
    if meta.get("time_sampling") not in {"uniform", "source_pts"}:
        errors.append("meta time_sampling must be uniform or source_pts")
    if meta.get("state_frame") != "world":
        errors.append("meta state_frame must be world")
    if meta.get("orientation_order") != "wxyz":
        errors.append("meta orientation_order must be wxyz")
    if meta.get("orientation_semantics") != "reference_from_subject":
        errors.append("meta orientation_semantics must be reference_from_subject")
    if meta.get("pose_subject") not in {"camera", "body"}:
        errors.append("meta pose_subject must be camera or body")
    for key in ("subject_axes", "reference_axes"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            errors.append("meta %s must be a non-empty string" % key)
    if meta.get("scale_status") not in {"predicted_metric", "simulator_metric"}:
        errors.append("meta scale_status is invalid")
    domain = meta.get("coordinate_domain")
    if not isinstance(domain, str) or not domain.strip():
        errors.append("meta coordinate_domain must be a non-empty string")
    truth = meta.get("ground_truth_fields")
    if not isinstance(truth, list) \
            or any(not isinstance(value, str) or not value.strip()
                   for value in truth):
        errors.append("meta ground_truth_fields must be a string list")
    sources = meta.get("state_sources")
    expected = {"p", "q", "v", "a", "j"}
    if not isinstance(sources, dict) or set(sources) != expected \
            or any(not isinstance(value, str) or not value.strip()
                   for value in sources.values()):
        errors.append("meta state_sources must declare p/q/v/a/j")
    _validate_world_from_sequence(meta.get("world_from_sequence"), errors)
    _validate_camera(meta.get("camera"), depth, height, width, errors)

    fps = meta.get("fps")
    measured = _measured_fps(timestamps) if timestamps is not None else None
    if frames is not None and timestamps is not None:
        if measured is None:
            if fps is not None:
                errors.append("meta fps must be null for a single frame")
        elif not _is_number(fps) or not math.isclose(
                float(fps), measured, rel_tol=1e-6, abs_tol=1e-9):
            errors.append("meta fps %r != measured %.6g" % (fps, measured))


def summarize_sample(directory):
    directory = Path(directory)
    errors = []

    trajectory = _load_trajectory(directory / "trajectory.npz", errors)
    timestamps = _load_array(directory / "timestamps.npy", errors)
    depth = _load_array(directory / "depth.npy", errors)
    rgb = _load_array(directory / "rgb.npy", errors, required=False)
    meta = _load_json(directory / "meta.json", "meta.json", errors)

    field_frames = {}
    if trajectory is not None:
        for key, columns in TRAJECTORY_FIELDS.items():
            array = trajectory[key]
            if array.ndim != 2 or array.shape[1] != columns:
                errors.append(
                    "trajectory %s must be [N, %d]" % (key, columns))
                continue
            if array.dtype != np.float64:
                errors.append(
                    "trajectory %s dtype must be float64" % key)
                continue
            if not bool(np.all(np.isfinite(array))):
                errors.append("trajectory %s must be finite" % key)
                continue
            field_frames[key] = int(array.shape[0])
        frames = field_frames.get("p")
        if frames is None and field_frames:
            frames = next(iter(field_frames.values()))
        for key, rows in field_frames.items():
            if key != "p" and frames is not None and rows != frames:
                errors.append(
                    "trajectory %s frame count %d != %d"
                    % (key, rows, frames))
        if "q" in field_frames:
            norms = np.linalg.norm(trajectory["q"], axis=1)
            if not bool(np.all(norms > 0)):
                errors.append("quat must be non-zero")
            elif not bool(np.allclose(norms, 1.0, atol=1e-4, rtol=0)):
                errors.append("quat must be unit norm")
    else:
        frames = None

    height = 0
    width = 0
    if depth is not None:
        if depth.ndim != 3:
            errors.append("depth.npy must have 3 dimensions")
            depth = None
        elif depth.dtype != np.float32:
            errors.append("depth.npy dtype must be float32")
            depth = None
        else:
            height, width = int(depth.shape[1]), int(depth.shape[2])
            if height < 1 or width < 1:
                errors.append("depth frame size must be positive")
            if bool(np.any(np.isinf(depth))):
                errors.append("depth.npy must not contain Inf")
            valid = np.isfinite(depth)
            if bool(np.any(valid & (depth <= 0))):
                errors.append("depth.npy valid values must be positive")

    if timestamps is not None:
        if timestamps.ndim != 1 or timestamps.dtype != np.float64:
            errors.append("timestamps.npy must be [N] float64")
            timestamps = None
        else:
            if not bool(np.all(np.isfinite(timestamps))):
                errors.append("timestamps must be finite")
            elif len(timestamps) > 1 and not bool(
                    np.all(np.diff(timestamps) > 0)):
                errors.append("timestamps must be strictly increasing")

    if rgb is not None:
        if rgb.ndim != 4 or rgb.shape[3] != 3 or rgb.dtype != np.uint8:
            errors.append("rgb.npy must be [N, H, W, 3] uint8")
            rgb = None
        else:
            if depth is not None \
                    and tuple(rgb.shape[1:3]) != (height, width):
                errors.append("rgb and depth sizes differ")

    if frames is not None:
        if depth is not None and int(depth.shape[0]) != frames:
            errors.append("depth frame count %d != %d"
                          % (int(depth.shape[0]), frames))
        if timestamps is not None and int(timestamps.shape[0]) != frames:
            errors.append("timestamps frame count %d != %d"
                          % (int(timestamps.shape[0]), frames))
        if rgb is not None and int(rgb.shape[0]) != frames:
            errors.append("rgb frame count %d != %d"
                          % (int(rgb.shape[0]), frames))

    if meta is not None:
        _validate_meta(meta, timestamps, frames, depth, height, width, errors)

    frames_out = frames if frames is not None else 0
    if frames_out < 1:
        errors.append("sample has no frames")

    return {
        "schema": SEQUENCE_SCHEMA,
        "frames": frames_out,
        "rgb_frames": frames_out if rgb is not None else 0,
        "depth_frames": frames_out if depth is not None else 0,
        "height": height,
        "width": width,
        "record_color": rgb is not None,
        "record_depth": depth is not None,
        "valid": not errors,
        "errors": errors,
    }


def require_published(directory):
    """Raise SampleAccessError unless directory is a complete published sequence."""
    directory = Path(directory)
    try:
        payload = json.loads(
            (directory / "record.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SampleAccessError(
            "unpublished sample: %s" % directory) from exc
    if not isinstance(payload, dict) or payload.get("schema") != SEQUENCE_SCHEMA:
        raise SampleAccessError("unpublished sample: %s" % directory)
    if payload.get("status") != "ok":
        raise SampleAccessError("unpublished sample: %s" % directory)
    exit_code = payload.get("exit_code")
    if (isinstance(exit_code, bool) or not isinstance(exit_code, int)
            or exit_code != 0):
        raise SampleAccessError("unpublished sample: %s" % directory)
    summary = summarize_sample(directory)
    if not summary["valid"]:
        raise SampleAccessError(
            "unpublished sample: %s: %s"
            % (directory, "; ".join(summary["errors"])))
    for key in ("frames", "rgb_frames", "depth_frames"):
        value = payload.get(key)
        if (isinstance(value, bool) or not isinstance(value, int)
                or value != summary[key]):
            raise SampleAccessError("unpublished sample: %s" % directory)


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
