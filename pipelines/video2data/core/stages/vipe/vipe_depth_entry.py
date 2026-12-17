"""GPU-side adapter: locked ViPE artifacts -> neutral phase-1 prediction files.

This entry is the only place that imports ViPE/torch to decode native depth.
It writes depth.npy, valid.npy, geometry.npz and prediction.json one frame at a
time so dense depth never has to be materialized twice in host memory.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

RUNTIME_ROOT = Path(__file__).resolve().parents[4]
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))
ADAPTER_DIRECTORY = Path(__file__).resolve().parent


def drop_adapter_shadow():
    """Remove this adapter directory so ``import vipe`` finds the official package."""
    sys.path[:] = [entry for entry in sys.path
                   if Path(entry or ".").resolve() != ADAPTER_DIRECTORY]

from video2data.core.shared.storage.local import atomic_json, read_json, sha256
from video2data.core.stages.vipe.prediction_contract import (
    PREDICTION_ARRAYS,
    PREDICTION_SCHEMA_VERSION,
    validate_prediction,
)


def build_timeline(start_frame, end_frame_exclusive, pts):
    """Map local inference frames to source frame indices and source PTS."""
    values = np.asarray(pts, dtype=float)
    if (type(start_frame) is not int or type(end_frame_exclusive) is not int
            or not 0 <= start_frame < end_frame_exclusive <= len(values)):
        raise ValueError("invalid_window_range")
    return {"timestamps": values[start_frame:end_frame_exclusive].astype(np.float64),
            "source_frame_indices": np.arange(start_frame, end_frame_exclusive,
                                              dtype=np.int64)}


def assemble_prediction(depth, valid, camera_to_world, intrinsics, timeline):
    """Assemble the neutral record; array lengths must agree with the timeline."""
    depth = np.asarray(depth)
    valid = np.asarray(valid)
    camera_to_world = np.asarray(camera_to_world)
    timestamps = np.asarray(timeline["timestamps"], dtype=np.float64)
    indices = np.asarray(timeline["source_frame_indices"], dtype=np.int64)
    count = len(timestamps)
    if (depth.shape[:1] != (count,) or valid.shape[:1] != (count,)
            or camera_to_world.shape[:1] != (count,)):
        raise ValueError("depth_frame_count_mismatch")
    return {"depth": depth, "valid": valid, "timestamps": timestamps,
            "source_frame_indices": indices, "camera_to_world": camera_to_world,
            "intrinsics": None if intrinsics is None else np.asarray(intrinsics),
            "scale_status": "predicted_metric", "metric_ground_truth": False}


def read_native_geometry(artifacts, stem):
    """Read ViPE pose/intrinsics artifacts without importing models in the main runtime."""
    root = Path(artifacts)
    pose_path = root / "pose" / (stem + ".npz")
    intrinsics_path = root / "intrinsics" / (stem + ".npz")
    if not pose_path.is_file():
        raise ValueError("pose_artifact_missing")
    poses = np.load(pose_path, allow_pickle=False)
    camera_to_world = np.asarray(poses["data"], dtype=np.float64)
    if "inds" not in poses or not np.array_equal(poses["inds"], np.arange(len(camera_to_world))):
        raise ValueError("pose_frame_indices_mismatch")
    intrinsics = None
    if intrinsics_path.is_file():
        values = np.load(intrinsics_path, allow_pickle=False)
        data = np.asarray(values["data"], dtype=np.float64)
        if data.shape != (len(camera_to_world), 4):
            raise ValueError("intrinsics_frame_count_mismatch")
        if not np.array_equal(values["inds"], np.arange(len(camera_to_world))):
            raise ValueError("intrinsics_frame_indices_mismatch")
        intrinsics = np.tile(np.eye(3), (len(data), 1, 1))
        intrinsics[:, 0, 0], intrinsics[:, 1, 1] = data[:, 0], data[:, 1]
        intrinsics[:, 0, 2], intrinsics[:, 1, 2] = data[:, 2], data[:, 3]
    return camera_to_world, intrinsics


def read_native_depth(artifacts, stem):
    """Yield (frame index, depth) from ViPE's zipped EXR depth artifacts."""
    drop_adapter_shadow()
    from vipe.utils.io import read_depth_artifacts
    path = Path(artifacts) / "depth" / (stem + ".zip")
    if not path.is_file():
        raise ValueError("depth_artifact_missing")
    yield from read_depth_artifacts(path)


def write_prediction(directory, depth_frames, timestamps, source_frame_indices,
                     camera_to_world, intrinsics=None, backend="vipe", model=None,
                     image_geometry=None, source_size=None):
    """Write neutral prediction files with bounded memory and hashes in prediction.json."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    times = np.asarray(timestamps, dtype=np.float64)
    indices = np.asarray(source_frame_indices, dtype=np.int64)
    poses = np.asarray(camera_to_world, dtype=np.float64)
    count = len(times)
    if poses.shape[:1] != (count,) or len(indices) != count:
        raise ValueError("depth_frame_count_mismatch")
    depth_array = valid_array = None
    depth_shape = None
    frames = 0
    try:
        for position, frame in depth_frames:
            if int(position) != frames:
                raise ValueError("depth_frame_index_mismatch")
            values = frame.cpu().numpy() if hasattr(frame, "cpu") else np.asarray(frame)
            values = np.asarray(values, dtype=np.float32)
            if values.ndim != 2:
                raise ValueError("depth_frame_shape_invalid")
            if depth_array is None:
                depth_shape = tuple(int(value) for value in values.shape)
                depth_array = np.lib.format.open_memmap(
                    directory / "depth.npy", mode="w+", dtype=np.float32,
                    shape=(count,) + values.shape)
                valid_array = np.lib.format.open_memmap(
                    directory / "valid.npy", mode="w+", dtype=np.bool_,
                    shape=(count,) + values.shape)
            elif values.shape != depth_array.shape[1:]:
                raise ValueError("depth_frame_shape_invalid")
            if frames >= count:
                raise ValueError("depth_frame_count_mismatch")
            depth_array[frames] = values
            valid_array[frames] = np.isfinite(values) & (values > 0)
            frames += 1
        if depth_array is None or frames != count:
            raise ValueError("depth_frame_count_mismatch")
    finally:
        if depth_array is not None:
            depth_array.flush()
            valid_array.flush()
            del depth_array, valid_array
    geometry = {"camera_to_world": poses, "timestamps": times,
                "source_frame_indices": indices}
    if intrinsics is not None:
        geometry["intrinsics"] = np.asarray(intrinsics, dtype=np.float64)
    np.savez_compressed(directory / "geometry.npz", **geometry)
    record = {"depth": np.load(directory / "depth.npy", mmap_mode="r"),
              "valid": np.load(directory / "valid.npy", mmap_mode="r"),
              "timestamps": times, "source_frame_indices": indices,
              "camera_to_world": poses,
              "intrinsics": None if intrinsics is None else np.asarray(intrinsics),
              "scale_status": "predicted_metric", "metric_ground_truth": False}
    summary = validate_prediction(record)
    if image_geometry is None and source_size is not None:
        if (not isinstance(source_size, (list, tuple))
                or len(source_size) != 2
                or any(type(value) is not int or value <= 0
                       for value in source_size)):
            raise ValueError("invalid_source_size")
        image_geometry = {
            "transform": "full_image_resize",
            "source_size": [int(source_size[0]), int(source_size[1])],
            "depth_size": [int(depth_shape[0]), int(depth_shape[1])],
            "intrinsics_space": "depth_pixels",
            "verified": True,
            "evidence": (
                f"full source frame {source_size[0]}x{source_size[1]} "
                f"mapped to depth raster {depth_shape[0]}x{depth_shape[1]}"),
        }
    manifest = {
        "schema_version": PREDICTION_SCHEMA_VERSION,
        "backend": backend,
        "artifact_mode": "depth_pose",
        "scale_status": summary["scale_status"],
        "metric_ground_truth": False,
        "training_exportable": summary["training_exportable"],
        "frames": summary["frames"],
        "image_shape": list(record["depth"].shape[1:]),
        "valid_fraction": summary["valid_fraction"],
        "model": model or {},
        "files": [{"path": name, "size": (directory / name).stat().st_size,
                   "sha256": sha256(directory / name)} for name in PREDICTION_ARRAYS],
    }
    if image_geometry is not None:
        manifest["image_geometry"] = image_geometry
    atomic_json(directory / "prediction.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert ViPE artifacts to a neutral prediction.")
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--stem", required=True)
    parser.add_argument("--timeline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", default="vipe")
    parser.add_argument("--image-geometry", type=Path)
    parser.add_argument("--source-size", nargs=2, type=int,
                        metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args(argv)
    with np.load(args.timeline, allow_pickle=False) as data:
        timeline = {key: data[key] for key in data.files}
    camera_to_world, intrinsics = read_native_geometry(args.artifacts, args.stem)
    receipt = (read_json(args.image_geometry)
               if args.image_geometry else None)
    manifest = write_prediction(
        args.output, read_native_depth(args.artifacts, args.stem),
        timeline["timestamps"], timeline["source_frame_indices"],
        camera_to_world, intrinsics, backend=args.backend,
        image_geometry=receipt,
        source_size=tuple(args.source_size) if args.source_size else None)
    print(manifest["frames"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
