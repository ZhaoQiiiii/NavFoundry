"""Phase-1 prediction contract: one neutral record for depth, pose and PTS.

The record is produced by a GPU-side artifact adapter; the main runtime only
validates arrays and never imports torch or the model package. ``predicted_metric``
scale is exportable but is never promoted to ground truth.
"""
import numpy as np
from pathlib import Path

from video2data.common.storage.local import read_json, safe_child, sha256

PREDICTION_SCHEMA_VERSION = "zerofoundry-phase1-prediction-v1"
ARTIFACT_MODES = ("pose_only", "depth_pose")
PIPELINE_FOR_MODE = {"pose_only": "pose_only", "depth_pose": "default"}
SCALE_STATUSES = {"predicted_metric", "unverified"}
MANAGED_PROFILE = "zero-foundry"
LEGACY_MANAGED_PROFILE = "zerofoundry-managed-dataset-v1"
MANAGED_PROFILES = frozenset({MANAGED_PROFILE, LEGACY_MANAGED_PROFILE})
PREDICTION_ARRAYS = ("depth.npy", "valid.npy", "geometry.npz")


def artifact_mode(model):
    value = (model or {}).get("artifact_mode", "pose_only")
    if value not in ARTIFACT_MODES:
        raise ValueError("unknown_vipe_artifact_mode")
    return value


def validate_artifact_mode_for_profile(profile, model):
    """The managed profile must not silently run the pose-only pipeline."""
    if profile in MANAGED_PROFILES and artifact_mode(model) != "depth_pose":
        raise ValueError("managed_profile_requires_depth_pose")


def vipe_command(model, video, output, mode):
    if not model.get("executable"):
        raise ValueError("vipe_executable_required")
    return [model["executable"], "infer", str(video), "-p", PIPELINE_FOR_MODE[mode],
            "-o", str(output)]


def validate_phase1_prediction(record):
    """Validate the neutral prediction and report exportability without inventing truth."""
    depth = record.get("depth")
    valid = record.get("valid")
    if depth is None or valid is None:
        raise ValueError("invalid_depth_contract")
    depth = np.asarray(depth)
    valid = np.asarray(valid)
    if depth.ndim != 3 or not len(depth) or valid.shape != depth.shape or valid.dtype != np.bool_:
        raise ValueError("invalid_depth_contract")
    count = len(depth)
    times = np.asarray(record.get("timestamps"))
    if times.shape != (count,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("invalid_timestamps")
    indices = np.asarray(record.get("source_frame_indices"))
    if (indices.shape != (count,) or indices.dtype.kind not in "iu"
            or np.any(indices < 0) or np.any(np.diff(indices) <= 0)):
        raise ValueError("invalid_frame_indices")
    if not np.isfinite(depth[valid]).all() or np.any(depth[valid] <= 0):
        raise ValueError("invalid_valid_depth")
    poses = np.asarray(record.get("camera_to_world"))
    if poses.shape != (count, 4, 4) or not np.isfinite(poses).all():
        raise ValueError("invalid_camera_poses")
    rotations = poses[:, :3, :3]
    if (not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-3)
            or not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-6)):
        raise ValueError("invalid_rotation_or_homogeneous_row")
    scale_status = record.get("scale_status")
    if scale_status not in SCALE_STATUSES:
        raise ValueError("missing_scale_status")
    if record.get("metric_ground_truth") is True:
        raise ValueError("prediction_claims_ground_truth")
    intrinsics = record.get("intrinsics")
    if intrinsics is not None:
        intrinsics = np.asarray(intrinsics)
        if (intrinsics.shape != (count, 3, 3) or not np.isfinite(intrinsics).all()
                or np.any(intrinsics[:, 0, 0] <= 0) or np.any(intrinsics[:, 1, 1] <= 0)
                or not np.allclose(intrinsics[:, 2, :], [0, 0, 1])):
            raise ValueError("invalid_intrinsics")
    return {"frames": count, "valid_fraction": float(valid.mean()),
            "projection_available": intrinsics is not None or record.get("rays") is not None,
            "scale_status": scale_status,
            "training_exportable": scale_status == "predicted_metric",
            "metric_ground_truth": False}


def load_prediction(manifest_path):
    """Load and verify a GPU-written neutral prediction without importing models."""
    manifest_path = Path(manifest_path)
    directory = manifest_path.parent
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != PREDICTION_SCHEMA_VERSION:
        raise ValueError("invalid_prediction_schema")
    listed = {row["path"] for row in manifest.get("files") or []}
    if listed != set(PREDICTION_ARRAYS):
        raise ValueError("invalid_prediction_inventory")
    for row in manifest.get("files") or []:
        path = safe_child(directory, row["path"])
        if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError("prediction_file_integrity_failed")
    depth = np.load(directory / "depth.npy", mmap_mode="r")
    valid = np.load(directory / "valid.npy", mmap_mode="r")
    with np.load(directory / "geometry.npz", allow_pickle=False) as geometry:
        record = {"depth": depth, "valid": valid,
                  "timestamps": geometry["timestamps"],
                  "source_frame_indices": geometry["source_frame_indices"],
                  "camera_to_world": geometry["camera_to_world"],
                  "intrinsics": (geometry["intrinsics"] if "intrinsics" in geometry.files
                                 else None),
                  "scale_status": manifest.get("scale_status", "unverified"),
                  "metric_ground_truth": False,
                  "image_geometry": manifest.get("image_geometry")}
    validate_phase1_prediction(record)
    return record
