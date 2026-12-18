"""Unified sequence contract shared by scene2data and video2data."""

import hashlib
import json
from pathlib import Path

import numpy as np

SEQUENCE_SCHEMA = "sequence"
SEQUENCE_PRODUCERS = {"video2data", "scene2data"}
QUATERNION_ATOL = 1e-4

SEQUENCE_REQUIRED_FILES = (
    "depth.npy", "trajectory.npz", "timestamps.npy", "meta.json",
)
SEQUENCE_CAPTION_FILENAME = "caption.json"
SEQUENCE_TRAJECTORY_COLUMNS = {"p": 3, "q": 4, "v": 3, "a": 3, "j": 3}
SEQUENCE_TRAJECTORY_OPTIONAL = {
    "intrinsics", "native_intrinsics", "source_frame_indices",
}
SEQUENCE_META_FIELDS = {
    "depth_scale_m", "depth_invalid_value", "timestamps_unit",
    "time_sampling", "fps", "state_frame", "coordinate_domain",
    "pose_subject", "subject_axes", "reference_axes", "orientation_order",
    "orientation_semantics", "scale_status", "ground_truth_fields",
    "state_sources", "world_from_sequence", "camera",
}
SEQUENCE_TIME_SAMPLINGS = {"uniform", "source_pts"}
SEQUENCE_POSE_SUBJECTS = {"camera", "body"}
SEQUENCE_SCALE_STATUSES = {"predicted_metric", "simulator_metric"}
SEQUENCE_INTRINSICS_SOURCES = {"trajectory", "meta_camera", "unavailable"}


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


def check_depth(depth, frames, errors):
    if depth is None:
        return None, None
    if depth.ndim != 3:
        errors.append("depth.npy must have 3 dimensions")
        return None, None
    if depth.dtype != np.float32:
        errors.append("depth.npy dtype must be float32")
        return None, None
    height, width = int(depth.shape[1]), int(depth.shape[2])
    if height < 1 or width < 1:
        errors.append("depth frame size must be positive")
        return None, None
    if frames is not None and int(depth.shape[0]) != frames:
        errors.append("depth frame count %d != %d"
                      % (int(depth.shape[0]), frames))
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
        if array.dtype != np.float64:
            errors.append("trajectory %s dtype must be float64" % key)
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
        if array.dtype != np.float64:
            errors.append("trajectory %s dtype must be float64" % key)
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
    if indices is not None:
        if indices.dtype != np.int64:
            errors.append(
                "trajectory source_frame_indices dtype must be int64")
        elif indices.ndim != 1:
            errors.append("trajectory source_frame_indices must be [N]")
        elif int(indices.shape[0]) != frames:
            errors.append(
                "trajectory source_frame_indices frame count %d != %d"
                % (int(indices.shape[0]), frames))
        elif bool(np.any(indices < 0)):
            errors.append(
                "trajectory source_frame_indices must be non-negative")
        elif len(indices) > 1 and not bool(np.all(np.diff(indices) == 1)):
            errors.append(
                "trajectory source_frame_indices must be consecutive")
    check_quaternions(trajectory.get("q"), errors)
    return indices


def check_record(record, frames, errors):
    if record.get("status") != "ok":
        errors.append('record.status must be "ok"')
    producer = record.get("producer")
    if producer not in SEQUENCE_PRODUCERS:
        errors.append("record.producer must be one of %s"
                      % ", ".join(sorted(SEQUENCE_PRODUCERS)))
    sequence_id = record.get("sequence_id")
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        errors.append("record.sequence_id must be a non-empty string")
    domain = record.get("coordinate_domain")
    if not isinstance(domain, str) or not domain.strip():
        errors.append("record.coordinate_domain must be a non-empty string")
    color = record.get("record_color")
    if not isinstance(color, bool):
        errors.append("record.record_color must be a boolean")
    if frames is not None:
        recorded = record.get("frames")
        if isinstance(recorded, bool) or recorded != frames:
            errors.append("record.frames must be %d" % frames)
    if "source_sha256" in record and not is_sha256(record.get("source_sha256")):
        errors.append("record.source_sha256 must be a lowercase SHA-256")
    if "analysis_window_id" in record:
        value = record.get("analysis_window_id")
        if not isinstance(value, str) or not value.strip():
            errors.append("record.analysis_window_id must be a non-empty string")
    if "exit_code" in record:
        value = record.get("exit_code")
        if isinstance(value, bool) or not isinstance(value, int) or value != 0:
            errors.append("record.exit_code must be 0")
    source_range = None
    if "source_frame_range" in record:
        source_range = record.get("source_frame_range")
        if (not isinstance(source_range, list) or len(source_range) != 2
                or any(isinstance(value, bool) or not isinstance(value, int)
                       for value in source_range)
                or source_range[0] < 0
                or source_range[1] <= source_range[0]):
            errors.append(
                "record.source_frame_range must be a half-open [start, end)")
            source_range = None
        elif frames is not None and source_range[1] - source_range[0] != frames:
            errors.append("record.source_frame_range length != frames")
    return source_range


def check_sequence_files(root, record, has_color, errors, paths=None):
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
        path = paths.get(name) if paths is not None else None
        if path is None and paths is None:
            path = resolve_data_member(root, name, errors)
            if path is None:
                continue
        if path is None:
            continue
        if path.stat().st_size != size:
            errors.append("record.files.%s.bytes does not match file" % name)
        elif sha256_file(path) != digest:
            errors.append("record.files.%s.sha256 does not match file" % name)


def check_world_from_sequence(matrix, errors):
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


def check_sequence_meta(meta, height, width, trajectory, record,
                        timestamps, errors):
    if not isinstance(meta, dict):
        return
    if set(meta) != SEQUENCE_META_FIELDS:
        errors.append("meta.json fields must be exactly %s"
                      % "/".join(sorted(SEQUENCE_META_FIELDS)))
        return
    scale = meta.get("depth_scale_m")
    if not is_finite_number(scale) or float(scale) != 1.0:
        errors.append("meta depth_scale_m must be 1.0")
    if meta.get("depth_invalid_value") != "nan":
        errors.append('meta depth_invalid_value must be "nan"')
    if meta.get("timestamps_unit") != "seconds":
        errors.append("meta timestamps_unit must be seconds")
    if meta.get("time_sampling") not in SEQUENCE_TIME_SAMPLINGS:
        errors.append("meta time_sampling must be uniform or source_pts")
    if meta.get("state_frame") != "world":
        errors.append('meta state_frame must be "world"')
    domain = meta.get("coordinate_domain")
    if not isinstance(domain, str) or not domain.strip():
        errors.append("meta coordinate_domain must be a non-empty string")
    elif domain != record.get("coordinate_domain"):
        errors.append("meta coordinate_domain != record.coordinate_domain")
    if meta.get("pose_subject") not in SEQUENCE_POSE_SUBJECTS:
        errors.append("meta pose_subject must be camera or body")
    for key in ("subject_axes", "reference_axes"):
        value = meta.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append("meta %s must be a non-empty string" % key)
    if meta.get("orientation_order") != "wxyz":
        errors.append("meta orientation_order must be wxyz")
    if meta.get("orientation_semantics") != "reference_from_subject":
        errors.append("meta orientation_semantics must be reference_from_subject")
    if meta.get("scale_status") not in SEQUENCE_SCALE_STATUSES:
        errors.append("meta scale_status must be predicted_metric or simulator_metric")
    truth = meta.get("ground_truth_fields")
    if not isinstance(truth, list) \
            or any(not isinstance(value, str) or not value.strip()
                   for value in truth):
        errors.append("meta ground_truth_fields must be a string list")
    derivatives = set(trajectory or ()) & {"v", "a", "j"}
    expected_sources = {"p", "q"} | derivatives
    sources = meta.get("state_sources")
    if not isinstance(sources, dict) or set(sources) != expected_sources:
        errors.append("meta state_sources must declare exactly %s"
                      % ", ".join(sorted(expected_sources)))
    elif any(not isinstance(value, str) or not value.strip()
             for value in sources.values()):
        errors.append("meta state_sources values must be non-empty strings")
    check_world_from_sequence(meta.get("world_from_sequence"), errors)
    fps = meta.get("fps")
    measured = measured_fps(timestamps)
    if measured is None:
        if fps is not None:
            errors.append("meta fps must be null for a single frame")
    elif not is_finite_number(fps) or not np.isclose(
            float(fps), measured, rtol=1e-6, atol=1e-9):
        errors.append("meta fps does not match measured fps")
    camera = meta.get("camera")
    if not isinstance(camera, dict):
        errors.append("meta camera must be an object")
        return
    camera_width = camera.get("width")
    camera_height = camera.get("height")
    if not is_positive_int(camera_width) or not is_positive_int(camera_height):
        errors.append("meta camera width/height must be positive integers")
    elif height is not None and width is not None \
            and (camera_width, camera_height) != (width, height):
        errors.append("meta camera size %sx%s != depth %sx%s"
                      % (camera_width, camera_height, width, height))
    source = camera.get("intrinsics_source")
    if source not in SEQUENCE_INTRINSICS_SOURCES:
        errors.append("meta camera intrinsics_source must be trajectory, "
                      "meta_camera, or unavailable")
    if camera.get("body_extrinsics") is not None:
        errors.append("meta camera body_extrinsics must be null")
    for key, length in (("K", 9), ("D", 5), ("R", 9), ("P", 12)):
        if key in camera and finite_list(camera.get(key), length) is None:
            errors.append("meta camera %s must be %d finite values"
                          % (key, length))
    if "K" in camera:
        intrinsics = finite_list(camera.get("K"), 9)
        if intrinsics is not None and (
                intrinsics[0] <= 0 or intrinsics[4] <= 0):
            errors.append("meta camera focal length must be positive")
    if "frame_id" in camera:
        value = camera.get("frame_id")
        if not isinstance(value, str) or not value.strip():
            errors.append("meta camera frame_id must be a non-empty string")
    if "pitch_deg" in camera and not is_finite_number(camera.get("pitch_deg")):
        errors.append("meta camera pitch_deg must be a finite number")
    if "pitch_source" in camera:
        value = camera.get("pitch_source")
        if not isinstance(value, str) or not value.strip():
            errors.append("meta camera pitch_source must be a non-empty string")
    if source == "trajectory":
        if (trajectory or {}).get("intrinsics") is None:
            errors.append("meta camera intrinsics_source=trajectory requires intrinsics")
    if source == "meta_camera":
        if camera.get("K") is None:
            errors.append("meta camera intrinsics_source=meta_camera requires K")
    if source == "unavailable" and (trajectory or {}).get("intrinsics") is not None:
        errors.append("meta camera intrinsics_source=unavailable with intrinsics")
    native = (trajectory or {}).get("native_intrinsics") is not None
    space = camera.get("native_intrinsics_space")
    if native and space != "unverified":
        errors.append("meta camera native_intrinsics_space must be unverified")
    if space is not None and not native:
        errors.append("meta camera native_intrinsics_space without array")


def inspect_sequence_directory(directory):
    """Inspect a unified sequence directory, collecting every contract error."""
    root = Path(directory)
    errors = []
    record_path = resolve_data_member(root, "record.json", errors)
    record = (load_json_object(record_path, "record.json", errors)
              if record_path is not None else None)
    schema = record.get("schema") if record is not None else None
    if record is not None and schema != SEQUENCE_SCHEMA:
        errors.append("record.schema must be %r, got %r"
                      % (SEQUENCE_SCHEMA, schema))
        return {"errors": errors, "info": None, "frames": 0,
                "schema": schema if isinstance(schema, str) else None,
                "caption_errors": []}

    paths = {}
    required_names = list(SEQUENCE_REQUIRED_FILES)
    if record is not None and isinstance(record.get("files"), dict):
        for name in sorted((set(required_names) | {"rgb.npy"})
                           & set(record["files"])):
            resolved = resolve_data_member(root, name, errors)
            if resolved is not None:
                paths[name] = resolved
    else:
        for name in required_names:
            resolved = resolve_data_member(root, name, errors)
            if resolved is not None:
                paths[name] = resolved
    has_color = bool(record.get("record_color")) if record is not None else False
    rgb_candidate = root / "rgb.npy"
    if record is None or has_color:
        if rgb_candidate.is_file() or rgb_candidate.is_symlink():
            resolved = resolve_data_member(root, "rgb.npy", errors)
            if resolved is not None:
                paths["rgb.npy"] = resolved
                has_color = True
    meta = (load_json_object(paths["meta.json"], "meta.json", errors)
            if "meta.json" in paths else None)
    timestamps = (load_npy(paths["timestamps.npy"], "timestamps.npy", errors)
                  if "timestamps.npy" in paths else None)
    depth = (load_npy(paths["depth.npy"], "depth.npy", errors, mmap=True)
             if "depth.npy" in paths else None)
    trajectory = (load_npz(paths["trajectory.npz"], "trajectory.npz", errors)
                  if "trajectory.npz" in paths else None)
    rgb = (load_npy(paths["rgb.npy"], "rgb.npy", errors, mmap=True)
           if "rgb.npy" in paths else None)
    caption = None
    caption_path = None
    caption_errors = []
    caption_candidate = root / SEQUENCE_CAPTION_FILENAME
    if caption_candidate.exists() or caption_candidate.is_symlink():
        resolved = resolve_data_member(
            root, SEQUENCE_CAPTION_FILENAME, caption_errors)
        if resolved is not None:
            caption_path = resolved
            loaded_caption = load_json_object(
                resolved, SEQUENCE_CAPTION_FILENAME, caption_errors)
            if loaded_caption is not None:
                try:
                    from shared.sequence_caption.schema import validate_caption
                except ImportError:
                    caption_errors.append("caption: reader_unavailable")
                else:
                    caption_report = validate_caption(
                        loaded_caption, sequence_dir=root)
                    if caption_report["passed"]:
                        caption = loaded_caption
                    else:
                        for error in caption_report["errors"]:
                            caption_errors.append("caption: %s" % error)

    check_timestamps(timestamps, "timestamps.npy", errors)
    frames = (int(timestamps.shape[0])
              if timestamps is not None and timestamps.ndim == 1 else None)
    if frames is not None and frames < 1:
        errors.append("sequence has no frames")
    check_sequence_trajectory(trajectory, frames, errors)
    height = width = None
    if depth is not None:
        height, width = check_depth(depth, frames, errors)
    if rgb is not None:
        if rgb.ndim != 4 or rgb.shape[3] != 3 or rgb.dtype != np.uint8:
            errors.append("rgb.npy must be [N, H, W, 3] uint8")
        else:
            if frames is not None and int(rgb.shape[0]) != frames:
                errors.append("rgb frame count %d != %d"
                              % (int(rgb.shape[0]), frames))
            if height is not None \
                    and tuple(rgb.shape[1:3]) != (height, width):
                errors.append("rgb and depth sizes differ")
    source_range = check_record(record, frames, errors) if record else None
    if record is not None:
        check_sequence_files(root, record, has_color, errors, paths)
        if record.get("record_color") is not has_color:
            errors.append("record.record_color does not match rgb.npy")
    if record is not None and meta is not None and frames is not None:
        check_sequence_meta(meta, height, width, trajectory, record,
                            timestamps, errors)
    if trajectory is not None and source_range is not None:
        indices = trajectory.get("source_frame_indices")
        if indices is not None and indices.ndim == 1 and len(indices) > 0:
            if int(indices[0]) != source_range[0] \
                    or int(indices[-1]) != source_range[1] - 1:
                errors.append(
                    "source_frame_indices do not match record.source_frame_range")
    if errors:
        return {"errors": errors, "info": None, "frames": frames or 0,
                "schema": schema, "caption_errors": caption_errors}
    intrinsics = trajectory.get("intrinsics")
    if intrinsics is None:
        camera = meta["camera"]
        if camera.get("intrinsics_source") == "meta_camera":
            values = finite_list(camera.get("K"), 9)
            if values is not None:
                intrinsics = np.repeat(
                    np.asarray(values, dtype=np.float64).reshape(1, 3, 3),
                    frames, axis=0)
    trajectory_view = {
        "p": trajectory["p"],
        "q": trajectory["q"],
        "intrinsics": intrinsics,
        "source_frame_indices": trajectory.get("source_frame_indices"),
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
        "rgb_path": paths.get("rgb.npy") if has_color else None,
        "depth_path": paths["depth.npy"],
        "caption": caption,
        "caption_path": caption_path,
    }
    return {"errors": errors, "info": info, "frames": frames or 0,
            "schema": schema, "caption_errors": caption_errors}
