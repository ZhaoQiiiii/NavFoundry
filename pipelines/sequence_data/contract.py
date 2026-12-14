"""Fixed contracts and validation for scene samples and video sequences."""

import hashlib
import json
from pathlib import Path

import numpy as np

SAMPLE_SCHEMA = "zero-foundry/sample-v1"
SEQUENCE_SCHEMA = "zero-foundry/sequence-v1"
SEQUENCE_PRODUCER = "video2data"
QUATERNION_ATOL = 1e-4

SCENE_REQUIRED_FILES = (
    "depth.npy", "trajectory.npz", "timestamps.npy",
    "goal.json", "meta.json",
)
SEQUENCE_REQUIRED_FILES = (
    "depth.npy", "trajectory.npz", "timestamps.npy", "meta.json",
)
SCENE_META_FIELDS = {
    "camera", "depth_scale_m", "timestamps_unit", "fps",
    "state_frame", "orientation_order",
}
SCENE_TRAJECTORY_COLUMNS = {"p": 3, "v": 3, "a": 3, "j": 3, "q": 4}
SEQUENCE_TRAJECTORY_COLUMNS = {"p": 3, "q": 4, "v": 3, "a": 3, "j": 3}
SEQUENCE_TRAJECTORY_OPTIONAL = {
    "intrinsics", "native_intrinsics", "source_frame_indices",
}
SEQUENCE_META_TEXT_FIELDS = {
    "depth_invalid_value": "nan",
    "timestamps_unit": "seconds",
    "time_sampling": "source_pts",
    "state_frame": "estimated_world",
    "pose_subject": "camera",
    "subject_axes": "OpenCV_right_down_forward",
    "reference_axes": "unspecified",
    "orientation_order": "wxyz",
    "orientation_semantics": "reference_from_subject",
    "scale_status": "predicted_metric",
    "goal_kind": "unavailable",
}
SCENE_STATE_SOURCES = {
    "p": "simulator_odom",
    "v": "simulator_odom",
    "q": "simulator_odom",
    "a": "finite_difference",
    "j": "finite_difference",
}


def reject_json_constant(value):
    raise ValueError("non-finite JSON constant %s" % value)


def load_json_object(path, name, errors):
    """Load a strict JSON object; NaN/Infinity literals are rejected."""
    try:
        payload = json.loads(
            Path(path).read_text(encoding="utf-8"),
            parse_constant=reject_json_constant)
    except (OSError, ValueError) as exc:
        errors.append("invalid %s: %s" % (name, exc))
        return None
    if not isinstance(payload, dict):
        errors.append("%s must be an object" % name)
        return None
    return payload


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_sha256(value):
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def finite_list(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(number) for number in numbers):
        return None
    return numbers


def is_finite_number(value):
    return (not isinstance(value, bool)
            and isinstance(value, (int, float))
            and np.isfinite(float(value)))


def is_positive_int(value):
    return (isinstance(value, int) and not isinstance(value, bool)
            and value > 0)


def measured_fps(timestamps):
    if timestamps is None or len(timestamps) < 2:
        return None
    diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
    if not bool(np.all(diffs > 0)):
        return None
    return float(1.0 / np.median(diffs))


def is_uniform_timeline(timestamps):
    if timestamps is None or len(timestamps) < 2:
        return False
    diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
    return bool(np.allclose(diffs, np.median(diffs),
                            rtol=1e-6, atol=1e-9))


def resolve_data_member(root, name, errors):
    """Resolve a file listed in a record, refusing absolute and escaping paths."""
    if not isinstance(name, str) or not name:
        errors.append("file name must be a non-empty string")
        return None
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        errors.append("%s must be a relative path inside the sequence" % name)
        return None
    resolved_root = Path(root).resolve()
    try:
        resolved = (Path(root) / relative).resolve()
    except OSError as exc:
        errors.append("invalid path %s: %s" % (name, exc))
        return None
    if not resolved.is_relative_to(resolved_root):
        errors.append("%s escapes the sequence directory" % name)
        return None
    if not resolved.is_file():
        errors.append("missing %s" % name)
        return None
    return resolved


def load_npy(path, name, errors, mmap=False):
    try:
        return np.load(path, mmap_mode="r" if mmap else None,
                       allow_pickle=False)
    except Exception as exc:
        errors.append("invalid %s: %s" % (name, exc))
        return None


def load_npz(path, name, errors):
    try:
        with np.load(path, allow_pickle=False) as data:
            return {key: np.array(data[key]) for key in data.files}
    except Exception as exc:
        errors.append("invalid %s: %s" % (name, exc))
        return None


def check_timestamps(timestamps, name, errors):
    if timestamps is None:
        return
    if timestamps.ndim != 1 or timestamps.dtype != np.float64:
        errors.append("%s must be [N] float64" % name)
        return
    if not bool(np.all(np.isfinite(timestamps))):
        errors.append("%s must be finite" % name)
        return
    if len(timestamps) > 1 and not bool(np.all(np.diff(timestamps) > 0)):
        errors.append("%s must be strictly increasing" % name)


def check_quaternions(q, errors, name="trajectory.npz q"):
    if q is None or q.ndim != 2 or q.shape[1] != 4:
        return
    norms = np.linalg.norm(q, axis=1)
    if not bool(np.all(norms > 0)):
        errors.append("%s must be non-zero" % name)
        return
    if not bool(np.allclose(norms, 1.0, atol=QUATERNION_ATOL, rtol=0)):
        errors.append("%s must be unit norm" % name)
        return
    if len(q) > 1:
        dots = np.sum(q[1:] * q[:-1], axis=1)
        if bool(np.any(dots < 0)):
            errors.append(
                "%s must have sign-aligned adjacent quaternions" % name)


def check_camera_scene(camera, height, width, errors):
    if not isinstance(camera, dict):
        errors.append("meta camera must be an object")
        return
    frame_id = camera.get("frame_id")
    if not isinstance(frame_id, str) or not frame_id.strip():
        errors.append("camera frame_id must be a non-empty string")
    for key, length in (("K", 9), ("D", 5), ("R", 9), ("P", 12)):
        if finite_list(camera.get(key), length) is None:
            errors.append("camera %s must be %d finite values"
                          % (key, length))
    intrinsics = finite_list(camera.get("K"), 9)
    if intrinsics is not None and (
            intrinsics[0] <= 0.0 or intrinsics[4] <= 0.0):
        errors.append("camera focal length must be positive")
    camera_width = camera.get("width")
    camera_height = camera.get("height")
    if not is_positive_int(camera_width) or not is_positive_int(camera_height):
        errors.append("camera width/height must be positive integers")
    elif (camera_width, camera_height) != (width, height):
        errors.append("camera size %sx%s != depth %sx%s"
                      % (camera_width, camera_height, width, height))
    if not is_finite_number(camera.get("pitch_deg")):
        errors.append("camera pitch_deg must be a finite number")
    source = camera.get("pitch_source")
    if not isinstance(source, str) or not source.strip():
        errors.append("camera pitch_source must be a non-empty string")


def check_goal(goal, errors):
    if goal is None:
        return
    if goal.get("frame") != "world":
        errors.append("goal frame must be world")
    position = finite_list(goal.get("position"), 3)
    if position is None:
        errors.append("goal position must be 3 finite values")
    orientation = finite_list(goal.get("orientation"), 4)
    if orientation is None:
        errors.append("goal orientation must be 4 finite values")
    elif not np.isclose(np.linalg.norm(orientation), 1.0,
                        atol=QUATERNION_ATOL, rtol=0):
        errors.append("goal orientation must be a unit quaternion")


def check_depth(depth, schema, frames, errors):
    if depth is None:
        return None, None
    if depth.ndim != 3:
        errors.append("depth.npy must have 3 dimensions")
        return None, None
    expected = np.uint16 if schema == SAMPLE_SCHEMA else np.float32
    if depth.dtype != expected:
        errors.append("depth.npy dtype must be %s for %s"
                      % (np.dtype(expected).name, schema))
        return None, None
    height, width = int(depth.shape[1]), int(depth.shape[2])
    if height < 1 or width < 1:
        errors.append("depth frame size must be positive")
        return None, None
    if frames is not None and int(depth.shape[0]) != frames:
        errors.append("depth frame count %d != %d"
                      % (int(depth.shape[0]), frames))
    if schema == SEQUENCE_SCHEMA:
        check_depth_values(depth, height, width, errors)
    return height, width


def check_depth_values(depth, height, width, errors):
    rows_per_chunk = max(1, 4_000_000 // max(height * width, 1))
    for start in range(0, int(depth.shape[0]), rows_per_chunk):
        block = np.asarray(depth[start:start + rows_per_chunk])
        if bool(np.any(np.isinf(block))):
            errors.append("depth.npy must not contain Inf")
            return
        valid = np.isfinite(block)
        if bool(np.any(valid & (block <= 0))):
            errors.append("depth.npy valid values must be positive")
            return


def check_scene_trajectory(trajectory, frames, errors):
    if trajectory is None:
        return None
    if set(trajectory) != set(SCENE_TRAJECTORY_COLUMNS):
        errors.append(
            "trajectory.npz fields must be exactly p/v/a/j/q")
        return frames
    detected = None
    for key, columns in SCENE_TRAJECTORY_COLUMNS.items():
        array = trajectory[key]
        if array.ndim != 2 or array.shape[1] != columns:
            errors.append("trajectory %s must be [N, %d]" % (key, columns))
            continue
        if array.dtype != np.float32:
            errors.append("trajectory %s dtype must be float32" % key)
            continue
        if not bool(np.all(np.isfinite(array))):
            errors.append("trajectory %s must be finite" % key)
            continue
        rows = int(array.shape[0])
        if detected is None:
            detected = rows
        elif rows != detected:
            errors.append("trajectory %s frame count %d != %d"
                          % (key, rows, detected))
    if frames is not None and detected is not None and detected != frames:
        errors.append("trajectory frame count %d != %d"
                      % (detected, frames))
    check_quaternions(trajectory.get("q"), errors)
    return detected


def check_sequence_trajectory(trajectory, frames, errors):
    if trajectory is None:
        return
    known = set(SEQUENCE_TRAJECTORY_COLUMNS) | SEQUENCE_TRAJECTORY_OPTIONAL
    unknown = set(trajectory) - known
    if unknown:
        errors.append("trajectory.npz has unknown fields: %s"
                      % ", ".join(sorted(unknown)))
    for key in ("p", "q"):
        array = trajectory.get(key)
        columns = SEQUENCE_TRAJECTORY_COLUMNS[key]
        if array is None:
            errors.append("trajectory.npz is missing %s" % key)
            continue
        if array.ndim != 2 or array.shape[1] != columns:
            errors.append("trajectory %s must be [N, %d]" % (key, columns))
            continue
        if array.dtype != np.float64:
            errors.append("trajectory %s dtype must be float64" % key)
            continue
        if not bool(np.all(np.isfinite(array))):
            errors.append("trajectory %s must be finite" % key)
            continue
        if int(array.shape[0]) != frames:
            errors.append("trajectory %s frame count %d != %d"
                          % (key, int(array.shape[0]), frames))
    for key in ("v", "a", "j"):
        array = trajectory.get(key)
        if array is None:
            continue
        if array.ndim != 2 or array.shape[1] != 3:
            errors.append("trajectory %s must be [N, 3]" % key)
            continue
        if array.dtype not in (np.float32, np.float64):
            errors.append("trajectory %s must be float32 or float64" % key)
            continue
        if not bool(np.all(np.isfinite(array))):
            errors.append("trajectory %s must be finite" % key)
            continue
        if int(array.shape[0]) != frames:
            errors.append("trajectory %s frame count %d != %d"
                          % (key, int(array.shape[0]), frames))
    for key in ("intrinsics", "native_intrinsics"):
        array = trajectory.get(key)
        if array is None:
            continue
        if array.ndim != 3 or array.shape[1:] != (3, 3):
            errors.append("trajectory %s must be [N, 3, 3]" % key)
            continue
        if array.dtype not in (np.float32, np.float64):
            errors.append("trajectory %s must be float32 or float64" % key)
            continue
        if not bool(np.all(np.isfinite(array))):
            errors.append("trajectory %s must be finite" % key)
            continue
        if int(array.shape[0]) != frames:
            errors.append("trajectory %s frame count %d != %d"
                          % (key, int(array.shape[0]), frames))
            continue
        if bool(np.any(array[:, 0, 0] <= 0)) \
                or bool(np.any(array[:, 1, 1] <= 0)):
            errors.append("trajectory %s focal length must be positive" % key)
    indices = trajectory.get("source_frame_indices")
    if indices is None:
        errors.append("trajectory.npz is missing source_frame_indices")
    elif indices.dtype != np.int64:
        errors.append("trajectory source_frame_indices dtype must be int64")
    elif indices.ndim != 1:
        errors.append("trajectory source_frame_indices must be [N]")
    elif int(indices.shape[0]) != frames:
        errors.append("trajectory source_frame_indices frame count %d != %d"
                      % (int(indices.shape[0]), frames))
    elif bool(np.any(indices < 0)):
        errors.append("trajectory source_frame_indices must be non-negative")
    elif len(indices) > 1 and not bool(np.all(np.diff(indices) == 1)):
        errors.append(
            "trajectory source_frame_indices must be consecutive")
    check_quaternions(trajectory.get("q"), errors)
    return indices


def check_scene_record(record, frames, has_color, errors):
    if record.get("status") != "ok":
        errors.append('record.status must be "ok"')
    exit_code = record.get("exit_code")
    if isinstance(exit_code, bool) or exit_code != 0:
        errors.append("record.exit_code must be 0")
    record_color = record.get("record_color")
    if not isinstance(record_color, int) or isinstance(record_color, bool) \
            or record_color not in (0, 1):
        errors.append("record.record_color must be 0 or 1")
    elif bool(record_color) != has_color:
        errors.append("record.record_color does not match rgb.npy")
    if frames is not None:
        expected = {"frames": frames,
                    "depth_frames": frames,
                    "rgb_frames": frames if has_color else 0}
        for key, value in expected.items():
            actual = record.get(key)
            if isinstance(actual, bool) or actual != value:
                errors.append("record.%s must be %d" % (key, value))


def check_sequence_record(record, frames, errors):
    if record.get("status") != "ok":
        errors.append('record.status must be "ok"')
    if record.get("producer") != SEQUENCE_PRODUCER:
        errors.append("record.producer must be %r" % SEQUENCE_PRODUCER)
    sequence_id = record.get("sequence_id")
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        errors.append("record.sequence_id must be a non-empty string")
    if not is_sha256(record.get("source_sha256")):
        errors.append("record.source_sha256 must be a lowercase SHA-256")
    source_range = record.get("source_frame_range")
    if (not isinstance(source_range, list) or len(source_range) != 2
            or any(isinstance(value, bool) or not isinstance(value, int)
                   for value in source_range)
            or source_range[0] < 0 or source_range[1] <= source_range[0]):
        errors.append(
            "record.source_frame_range must be a half-open [start, end)")
        source_range = None
    elif frames is not None and source_range[1] - source_range[0] != frames:
        errors.append("record.source_frame_range length != frames")
    for key in ("analysis_window_id", "coordinate_domain"):
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append("record.%s must be a non-empty string" % key)
    color = record.get("record_color")
    if not isinstance(color, bool):
        errors.append("record.record_color must be a boolean")
    if frames is not None:
        recorded = record.get("frames")
        if isinstance(recorded, bool) or recorded != frames:
            errors.append("record.frames must be %d" % frames)
    return source_range


def check_sequence_meta(meta, frames, height, width, trajectory, record,
                        timestamps, errors):
    if not isinstance(meta, dict):
        return
    scale = meta.get("depth_scale_m")
    if not is_finite_number(scale) or float(scale) != 1.0:
        errors.append("meta depth_scale_m must be 1.0")
    for key, expected in SEQUENCE_META_TEXT_FIELDS.items():
        if meta.get(key) != expected:
            errors.append("meta %s must be %r" % (key, expected))
    fps = meta.get("fps")
    measured = measured_fps(timestamps)
    if measured is None:
        errors.append("sequence timestamps cannot provide a measured fps")
    elif not is_finite_number(fps) or not np.isclose(
            float(fps), measured, rtol=1e-6, atol=1e-9):
        errors.append("meta fps does not match measured fps")
    domain = meta.get("coordinate_domain")
    if not isinstance(domain, str) or not domain.strip():
        errors.append("meta coordinate_domain must be a non-empty string")
    elif domain != record.get("coordinate_domain"):
        errors.append("meta coordinate_domain != record.coordinate_domain")
    truth = meta.get("ground_truth_fields")
    if truth != []:
        errors.append("meta ground_truth_fields must be empty")
    sources = meta.get("state_sources")
    derivative_keys = set(trajectory or ()) & {"v", "a", "j"}
    expected_sources = {"p", "q"} | derivative_keys
    if not isinstance(sources, dict) or set(sources) != expected_sources:
        errors.append("meta state_sources must declare exactly %s"
                      % ", ".join(sorted(expected_sources)))
    else:
        if sources.get("p") != "vipe_estimated" \
                or sources.get("q") != "vipe_estimated":
            errors.append("meta state_sources p/q must be vipe_estimated")
        for key in sorted(derivative_keys):
            if not isinstance(sources.get(key), str) or not sources[key].strip():
                errors.append("meta state_sources %s must name its source" % key)
    camera = meta.get("camera")
    if not isinstance(camera, dict):
        errors.append("meta camera must be an object")
        return
    camera_width = camera.get("width")
    camera_height = camera.get("height")
    if not is_positive_int(camera_width) or not is_positive_int(camera_height):
        errors.append("meta camera width/height must be positive integers")
    elif (camera_width, camera_height) != (width, height):
        errors.append("meta camera size %sx%s != depth %sx%s"
                      % (camera_width, camera_height, width, height))
    intrinsics = (trajectory or {}).get("intrinsics") is not None
    source = camera.get("intrinsics_source")
    if intrinsics and source != "trajectory":
        errors.append("meta camera intrinsics_source must be trajectory")
    if not intrinsics and source != "unavailable":
        errors.append("meta camera intrinsics_source must be unavailable")
    if camera.get("body_extrinsics") is not None:
        errors.append("meta camera body_extrinsics must be null")
    native = (trajectory or {}).get("native_intrinsics") is not None
    space = camera.get("native_intrinsics_space")
    if native and space != "unverified":
        errors.append("meta camera native_intrinsics_space must be unverified")
    if space is not None and not native:
        errors.append("meta camera native_intrinsics_space without array")


def check_sequence_files(root, record, frames, has_color, errors, paths=None):
    files = record.get("files")
    if not isinstance(files, dict):
        errors.append("record.files must be an object")
        return
    expected = set(SEQUENCE_REQUIRED_FILES)
    if has_color:
        expected.add("rgb.npy")
    if set(files) != expected:
        errors.append("record.files must list exactly %s"
                      % ", ".join(sorted(expected)))
    for name in sorted(set(files) & expected):
        entry = files[name]
        if not isinstance(entry, dict):
            errors.append("record.files.%s must be an object" % name)
            continue
        size = entry.get("bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            errors.append("record.files.%s.bytes must be an integer" % name)
            continue
        digest = entry.get("sha256")
        if not is_sha256(digest):
            errors.append("record.files.%s.sha256 must be a SHA-256" % name)
            continue
        if paths is not None:
            path = paths.get(name)
            if path is None:
                continue
        else:
            path = resolve_data_member(root, name, errors)
            if path is None:
                continue
        if path.stat().st_size != size:
            errors.append("record.files.%s.bytes does not match file" % name)
        elif sha256_file(path) != digest:
            errors.append("record.files.%s.sha256 does not match file" % name)


def inspect_scene(root, record, errors):
    frames = None
    paths = {}
    for name in SCENE_REQUIRED_FILES:
        resolved = resolve_data_member(root, name, errors)
        if resolved is not None:
            paths[name] = resolved
    meta = load_json_object(
        paths["meta.json"], "meta.json", errors) if "meta.json" in paths else None
    goal = load_json_object(
        paths["goal.json"], "goal.json", errors) if "goal.json" in paths else None
    timestamps = (load_npy(paths["timestamps.npy"], "timestamps.npy", errors)
                  if "timestamps.npy" in paths else None)
    depth = (load_npy(paths["depth.npy"], "depth.npy", errors, mmap=True)
             if "depth.npy" in paths else None)
    trajectory = (load_npz(paths["trajectory.npz"], "trajectory.npz", errors)
                  if "trajectory.npz" in paths else None)

    check_timestamps(timestamps, "timestamps.npy", errors)
    if timestamps is not None and timestamps.ndim == 1:
        frames = int(timestamps.shape[0])
    trajectory_frames = check_scene_trajectory(trajectory, frames, errors)
    if frames is None:
        frames = trajectory_frames
    if depth is not None and depth.ndim == 3 and frames is None:
        frames = int(depth.shape[0])

    height = width = None
    if depth is not None:
        height, width = check_depth(depth, SAMPLE_SCHEMA, frames, errors)
    if frames is not None and frames < 1:
        errors.append("sample has no frames")

    rgb_candidate = root / "rgb.npy"
    has_color = rgb_candidate.is_file() or rgb_candidate.is_symlink()
    rgb_path = None
    if has_color:
        rgb_path = resolve_data_member(root, "rgb.npy", errors)
        rgb = load_npy(rgb_path, "rgb.npy", errors, mmap=True) \
            if rgb_path is not None else None
        if rgb is not None:
            if rgb.ndim != 4 or rgb.shape[3] != 3 or rgb.dtype != np.uint8:
                errors.append("rgb.npy must be [N, H, W, 3] uint8")
            else:
                if frames is not None and int(rgb.shape[0]) != frames:
                    errors.append("rgb frame count %d != %d"
                                  % (int(rgb.shape[0]), frames))
                if height is not None and tuple(rgb.shape[1:3]) != (height, width):
                    errors.append("rgb and depth sizes differ")

    check_scene_record(record, frames, has_color, errors)
    check_goal(goal, errors)

    if meta is not None:
        if set(meta) != SCENE_META_FIELDS:
            errors.append(
                "meta.json fields must be exactly camera/depth_scale_m/"
                "timestamps_unit/fps/state_frame/orientation_order")
        else:
            scale = meta.get("depth_scale_m")
            if not is_finite_number(scale) or not np.isclose(
                    float(scale), 0.001, rtol=0, atol=1e-12):
                errors.append("meta depth_scale_m must be 0.001")
            if meta.get("timestamps_unit") != "seconds":
                errors.append("meta timestamps_unit must be seconds")
            if meta.get("state_frame") != "world":
                errors.append("meta state_frame must be world")
            if meta.get("orientation_order") != "wxyz":
                errors.append("meta orientation_order must be wxyz")
            if height is not None and width is not None:
                check_camera_scene(meta.get("camera"), height, width, errors)
            fps = meta.get("fps")
            measured = measured_fps(timestamps)
            if frames is not None and timestamps is not None:
                if measured is None:
                    if fps is not None:
                        errors.append("meta fps must be null for a single frame")
                elif not is_finite_number(fps) or not np.isclose(
                        float(fps), measured, rtol=1e-6, atol=1e-9):
                    errors.append("meta fps does not match measured fps")

    if errors:
        return None, frames or 0
    intrinsics = np.asarray(
        finite_list(meta["camera"]["K"], 9), dtype=np.float64).reshape(3, 3)
    meta_view = {
        "depth_scale_m": meta["depth_scale_m"],
        "depth_invalid_value": "zero",
        "timestamps_unit": meta["timestamps_unit"],
        "time_sampling": ("uniform" if is_uniform_timeline(timestamps)
                          else "observed"),
        "fps": meta["fps"],
        "state_frame": meta["state_frame"],
        "coordinate_domain": meta["state_frame"],
        "pose_subject": "body",
        "subject_axes": "unspecified",
        "reference_axes": "unspecified",
        "orientation_order": meta["orientation_order"],
        "orientation_semantics": "reference_from_subject",
        "scale_status": "simulator_metric",
        "ground_truth_fields": ["depth", "p", "v", "q"],
        "state_sources": dict(SCENE_STATE_SOURCES),
        "goal_kind": "task",
        "camera": dict(meta["camera"],
                       intrinsics_source="meta_camera",
                       body_extrinsics=None),
    }
    info = {
        "schema": SAMPLE_SCHEMA,
        "sequence_id": record.get("sequence_id") or root.resolve().name,
        "directory": root.resolve(),
        "timestamps": timestamps,
        "trajectory": {
            "p": trajectory["p"],
            "v": trajectory["v"],
            "a": trajectory["a"],
            "j": trajectory["j"],
            "q": trajectory["q"],
            "intrinsics": np.repeat(intrinsics[None], frames, axis=0),
            "source_frame_indices": None,
        },
        "meta": meta_view,
        "goal": goal,
        "rgb_path": rgb_path,
        "depth_path": paths["depth.npy"],
    }
    return info, frames


def inspect_sequence(root, record, errors):
    files = record.get("files") if isinstance(record.get("files"), dict) else {}
    has_color = bool(record.get("record_color"))
    listed = set(files)
    required_present = all(name in listed for name in SEQUENCE_REQUIRED_FILES)
    paths = {}
    for name in sorted((set(SEQUENCE_REQUIRED_FILES) | {"rgb.npy"}) & listed):
        resolved = resolve_data_member(root, name, errors)
        if resolved is not None:
            paths[name] = resolved
    meta = (load_json_object(paths["meta.json"], "meta.json", errors)
            if "meta.json" in paths else None)
    timestamps = (load_npy(paths["timestamps.npy"], "timestamps.npy", errors)
                  if "timestamps.npy" in paths else None)
    depth = (load_npy(paths["depth.npy"], "depth.npy", errors, mmap=True)
             if "depth.npy" in paths else None)
    trajectory = (load_npz(paths["trajectory.npz"], "trajectory.npz", errors)
                  if "trajectory.npz" in paths else None)
    rgb = None
    if has_color and "rgb.npy" in paths:
        rgb = load_npy(paths["rgb.npy"], "rgb.npy", errors, mmap=True)

    check_timestamps(timestamps, "timestamps.npy", errors)
    frames = int(timestamps.shape[0]) if (
        timestamps is not None and timestamps.ndim == 1) else None
    if frames is not None and frames < 2:
        errors.append("sequence-v1 requires at least two frames")
    check_sequence_trajectory(trajectory, frames, errors)
    height = width = None
    if depth is not None:
        height, width = check_depth(depth, SEQUENCE_SCHEMA, frames, errors)

    if rgb is not None:
        if rgb.ndim != 4 or rgb.shape[3] != 3 or rgb.dtype != np.uint8:
            errors.append("rgb.npy must be [N, H, W, 3] uint8")
        else:
            if frames is not None and int(rgb.shape[0]) != frames:
                errors.append("rgb frame count %d != %d"
                              % (int(rgb.shape[0]), frames))
            if height is not None and tuple(rgb.shape[1:3]) != (height, width):
                errors.append("rgb and depth sizes differ")
    if not required_present:
        errors.append("record.files is missing required data files")

    source_range = check_sequence_record(record, frames, errors)
    check_sequence_files(root, record, frames, has_color, errors, paths)
    if meta is not None and frames is not None \
            and height is not None and width is not None:
        check_sequence_meta(meta, frames, height, width, trajectory,
                            record, timestamps, errors)
    if trajectory is not None and source_range is not None:
        indices = trajectory.get("source_frame_indices")
        if indices is not None and indices.ndim == 1 and len(indices) > 0:
            if int(indices[0]) != source_range[0] \
                    or int(indices[-1]) != source_range[1] - 1:
                errors.append(
                    "source_frame_indices do not match record.source_frame_range")
    if errors:
        return None, frames or 0

    trajectory_view = {
        "p": trajectory["p"],
        "q": trajectory["q"],
        "intrinsics": trajectory.get("intrinsics"),
        "source_frame_indices": trajectory["source_frame_indices"],
    }
    for key in ("v", "a", "j", "native_intrinsics"):
        if key in trajectory:
            trajectory_view[key] = trajectory[key]
    meta_view = dict(meta)
    meta_view["camera"] = dict(meta["camera"])
    info = {
        "schema": SEQUENCE_SCHEMA,
        "sequence_id": record["sequence_id"],
        "directory": root.resolve(),
        "timestamps": timestamps,
        "trajectory": trajectory_view,
        "meta": meta_view,
        "goal": None,
        "rgb_path": paths.get("rgb.npy") if has_color else None,
        "depth_path": paths["depth.npy"],
    }
    return info, frames


def inspect_sequence_directory(directory):
    """Inspect a sample/sequence directory, collecting every contract error."""
    root = Path(directory)
    errors = []
    record_path = resolve_data_member(root, "record.json", errors)
    record = (load_json_object(record_path, "record.json", errors)
              if record_path is not None else None)
    schema = record.get("schema") if record is not None else None
    frames = 0
    info = None
    if record is not None:
        if schema == SAMPLE_SCHEMA:
            info, frames = inspect_scene(root, record, errors)
        elif schema == SEQUENCE_SCHEMA:
            info, frames = inspect_sequence(root, record, errors)
        else:
            errors.append(
                "record.schema must be %r or %r, got %r"
                % (SAMPLE_SCHEMA, SEQUENCE_SCHEMA, schema))
    return {
        "errors": errors,
        "info": info,
        "frames": frames or 0,
        "schema": schema if isinstance(schema, str) else None,
    }
