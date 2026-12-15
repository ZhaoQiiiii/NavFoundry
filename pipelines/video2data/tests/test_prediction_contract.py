"""Prediction contract: arrays, scale status and exportability."""
import numpy as np
import pytest

from video2data.common.storage.local import read_json
from video2data.tasks.alignment.camera_pose_estimate.prediction_contract import (
    load_prediction,
    validate_prediction,
)
from video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
    write_prediction,
)


def prediction_record(frames=3, height=4, width=5):
    times = np.arange(frames, dtype=float) * 0.1
    poses = np.tile(np.eye(4), (frames, 1, 1))
    depth = np.full((frames, height, width), 2.0, dtype=np.float32)
    valid = np.ones((frames, height, width), dtype=bool)
    intrinsics = np.tile(np.asarray([[3.0, 0.0, 2.0], [0.0, 3.0, 1.5], [0.0, 0.0, 1.0]]),
                         (frames, 1, 1))
    return {"depth": depth, "valid": valid, "timestamps": times,
            "source_frame_indices": np.arange(frames, dtype=np.int64),
            "camera_to_world": poses, "intrinsics": intrinsics,
            "scale_status": "predicted_metric", "metric_ground_truth": False}


def test_predicted_metric_is_exportable_but_never_ground_truth():
    summary = validate_prediction(prediction_record())
    assert summary["frames"] == 3
    assert summary["training_exportable"] is True
    assert summary["metric_ground_truth"] is False
    assert summary["projection_available"] is True
    assert summary["valid_fraction"] == 1.0

    unverified = prediction_record()
    unverified["scale_status"] = "unverified"
    assert validate_prediction(unverified)["training_exportable"] is False

    pretending = prediction_record()
    pretending["metric_ground_truth"] = True
    with pytest.raises(ValueError, match="prediction_claims_ground_truth"):
        validate_prediction(pretending)

    missing_scale = prediction_record()
    del missing_scale["scale_status"]
    with pytest.raises(ValueError, match="missing_scale_status"):
        validate_prediction(missing_scale)


def test_missing_or_misaligned_arrays_are_rejected():
    record = prediction_record()
    del record["depth"]
    with pytest.raises(ValueError, match="invalid_depth_contract"):
        validate_prediction(record)

    record = prediction_record()
    record["valid"] = np.ones((2, 4, 5), dtype=bool)
    with pytest.raises(ValueError, match="invalid_depth_contract"):
        validate_prediction(record)

    record = prediction_record()
    record["valid"] = record["valid"].astype(np.uint8)
    with pytest.raises(ValueError, match="invalid_depth_contract"):
        validate_prediction(record)

    record = prediction_record()
    record["timestamps"] = np.asarray([0.0, 0.2, 0.1])
    with pytest.raises(ValueError, match="invalid_timestamps"):
        validate_prediction(record)

    record = prediction_record()
    record["timestamps"] = np.asarray([0.0, 0.1])
    with pytest.raises(ValueError, match="invalid_timestamps"):
        validate_prediction(record)

    record = prediction_record()
    record["source_frame_indices"] = np.asarray([0, 2, 1])
    with pytest.raises(ValueError, match="invalid_frame_indices"):
        validate_prediction(record)

    record = prediction_record()
    record["depth"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid_valid_depth"):
        validate_prediction(record)

    record = prediction_record()
    record["depth"][0, 0, 0] = -1.0
    with pytest.raises(ValueError, match="invalid_valid_depth"):
        validate_prediction(record)

    record = prediction_record()
    record["camera_to_world"][1, :3, :3] = np.zeros((3, 3))
    with pytest.raises(ValueError, match="invalid_rotation_or_homogeneous_row"):
        validate_prediction(record)

    record = prediction_record()
    record["intrinsics"][0, 0, 0] = 0.0
    with pytest.raises(ValueError, match="invalid_intrinsics"):
        validate_prediction(record)


def test_projection_missing_is_reported_not_faked():
    record = prediction_record()
    record["intrinsics"] = None
    summary = validate_prediction(record)
    assert summary["projection_available"] is False


def test_prediction_cache_keeps_wire_schema_after_module_rename(tmp_path):
    output = tmp_path / "prediction"
    timestamps = np.asarray([0.2, 0.3], dtype=np.float64)
    source_frame_indices = np.asarray([2, 3], dtype=np.int64)
    depth = np.stack([np.full((4, 5), 2.0, dtype=np.float32),
                      np.full((4, 5), 3.0, dtype=np.float32)])
    camera_to_world = np.tile(np.eye(4), (2, 1, 1))
    receipt = {"transform": "full_image_resize", "source_size": [48, 64],
               "depth_size": [4, 5], "intrinsics_space": "depth_pixels",
               "verified": True, "evidence": "adapter resize receipt"}
    write_prediction(output, iter(enumerate(depth)), timestamps,
                     source_frame_indices, camera_to_world, None,
                     image_geometry=receipt)

    manifest = read_json(output / "prediction.json")
    assert manifest["schema_version"] == "zerofoundry-phase1-prediction-v1"

    loaded = load_prediction(output / "prediction.json")
    assert np.array_equal(np.asarray(loaded["depth"]), depth)
    assert np.array_equal(loaded["timestamps"], timestamps)
    assert np.array_equal(loaded["source_frame_indices"], source_frame_indices)
    assert np.array_equal(loaded["camera_to_world"], camera_to_world)
    assert loaded["image_geometry"] == receipt
