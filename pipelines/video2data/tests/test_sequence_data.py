"""Sequence writer: unclipped depth, pose round trip and geometry receipts."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from video2data.common.storage.local import sha256
from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    build_sequence_identity,
)
from video2data.tasks.conversion.dataset_export.sequence_data import (
    write_sequence_data,
)

SHA_A = "a" * 64
POLICY = {"export_color": False, "color_pts_tolerance_seconds": 0.04}


def sequence_clip(sha=SHA_A, source_indices=(4, 5, 6), timestamps=None,
                  depth=None, valid=None, camera_to_world=None,
                  scale_status="predicted_metric", intrinsics=None,
                  image_geometry=None, window="window_1", domain="domain_1",
                  sample_id="video_1"):
    indices = np.asarray(source_indices, dtype=np.int64)
    count = len(indices)
    if timestamps is None:
        times = indices.astype(np.float64) / 10.0
    else:
        times = np.asarray(timestamps, dtype=np.float64)
    if camera_to_world is None:
        poses = np.tile(np.eye(4), (count, 1, 1))
        poses[:, 0, 3] = 0.1 * times
        poses[:, 1, 3] = -0.2 * times
        poses[:, 2, 3] = 1.0 + 0.3 * times
    else:
        poses = np.asarray(camera_to_world, dtype=np.float64)
    if depth is None:
        depth = np.full((count, 4, 5), 2.0, dtype=np.float32)
    depth = np.asarray(depth)
    if valid is None:
        valid = np.ones(depth.shape, dtype=bool)
    valid = np.asarray(valid)
    clip = {
        "video_id": sha,
        "sample_id": sample_id,
        "source_frame_range": [int(indices[0]), int(indices[-1]) + 1],
        "analysis_window_id": window,
        "coordinate_domain": domain,
        "timestamps": times,
        "camera_to_world": poses,
        "source_frame_indices": indices,
        "depth": depth,
        "valid": valid,
        "scale_status": scale_status,
        "geometry_status": "ok",
        "shot_start": 0,
        "start_reason": "window_start",
        "end_reason": "window_end",
        "time_gap_threshold_seconds": 0.15,
    }
    if intrinsics is not None:
        clip["intrinsics"] = np.asarray(intrinsics)
    if image_geometry is not None:
        clip["image_geometry"] = image_geometry
    return clip


def write_video(path, colors, fps=10, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, size)
    assert writer.isOpened()
    for color in colors:
        writer.write(np.tile(np.asarray(color, dtype=np.uint8),
                             (size[1], size[0], 1)))
    writer.release()


def run_export(tmp_path, clips, sources=None, policy=None):
    staging = tmp_path / "dataset"
    result = write_sequence_data(
        staging,
        sources or [{"sample_id": "video_1", "path": "/input/a.mp4",
                     "sha256": SHA_A}],
        clips, policy or POLICY)
    return staging, result


def sequence_folder(staging, result, index=0):
    relative = result["index"]["sequences"][index]["relative_path"]
    return staging / relative


def verified_receipt(depth_size=(4, 5)):
    return {
        "transform": "full_image_resize",
        "source_size": [48, 64],
        "depth_size": list(depth_size),
        "intrinsics_space": "depth_pixels",
        "verified": True,
        "evidence": "adapter resize receipt for fixture",
    }


def test_sequence_preserves_unclipped_depth_and_source_pts(tmp_path):
    depth = np.full((3, 4, 5), 30.0, dtype=np.float32)
    depth[1, 2, 3] = 7.0
    valid = np.ones((3, 4, 5), dtype=bool)
    valid[1, 2, 3] = False
    clip = sequence_clip(timestamps=(12.5, 12.75, 13.5),
                         depth=depth, valid=valid)

    staging, result = run_export(tmp_path, [clip])

    assert result["counts"] == {"inputs": 1, "videos": 1,
                                "sequences": 1, "frames": 3}
    folder = sequence_folder(staging, result)
    stored = np.load(folder / "depth.npy", mmap_mode="r")
    assert stored.shape == (3, 4, 5)
    assert stored.dtype == np.float32
    assert np.all(np.asarray(stored[0]) == 30.0)
    assert np.isnan(stored[1, 2, 3])
    assert np.all(np.asarray(stored[2]) == 30.0)
    times = np.load(folder / "timestamps.npy")
    np.testing.assert_array_equal(times, [12.5, 12.75, 13.5])
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        np.testing.assert_array_equal(trajectory["source_frame_indices"],
                                      [4, 5, 6])
        assert trajectory["p"].dtype == np.float64
        assert trajectory["q"].dtype == np.float64
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["time_sampling"] == "source_pts"
    assert meta["depth_scale_m"] == 1.0
    assert meta["fps"] == pytest.approx(2.0)
    assert meta["goal_kind"] == "unavailable"
    assert meta["ground_truth_fields"] == []


def test_sequence_pose_round_trip(tmp_path):
    matrices = Rotation.from_euler(
        "xyz", [[0.3, -0.2, 0.1], [0.1, 0.4, -0.3], [-0.2, 0.05, 0.5]]
    ).as_matrix()
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, :3, :3] = matrices
    poses[:, :3, 3] = [[1.1, 2.2, 3.3], [-4.5, 5.6, -6.7], [7.8, -8.9, 9.0]]

    staging, result = run_export(
        tmp_path, [sequence_clip(camera_to_world=poses)])
    folder = sequence_folder(staging, result)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        p = trajectory["p"]
        q = trajectory["q"]
    rebuilt = np.tile(np.eye(4), (3, 1, 1))
    rebuilt[:, :3, :3] = Rotation.from_quat(
        q[:, [1, 2, 3, 0]]).as_matrix()
    rebuilt[:, :3, 3] = p
    np.testing.assert_allclose(rebuilt, poses, atol=1e-8, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0,
                               atol=1e-4, rtol=0)
    assert np.all(np.sum(q[1:] * q[:-1], axis=1) >= 0)


def test_old_prediction_without_geometry_remains_exportable(tmp_path):
    staging, result = run_export(tmp_path, [sequence_clip()])

    folder = sequence_folder(staging, result)
    assert {path.name for path in folder.iterdir()} == {
        "depth.npy", "trajectory.npz", "timestamps.npy",
        "meta.json", "record.json"}
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["camera"]["intrinsics_source"] == "unavailable"
    assert meta["camera"]["body_extrinsics"] is None
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        assert set(trajectory.files) == {"p", "q", "source_frame_indices"}
    record = json.loads((folder / "record.json").read_text())
    assert record["schema"] == "zero-foundry/sequence-v1"
    assert record["status"] == "ok"
    assert record["producer"] == "video2data"
    assert record["record_color"] is False
    assert set(record["files"]) == {
        "depth.npy", "trajectory.npz", "timestamps.npy", "meta.json"}


def test_unverified_intrinsics_are_not_projection_intrinsics(tmp_path):
    intrinsics = np.tile(np.eye(3) * 100.0, (3, 1, 1))
    intrinsics[:, 0, 2] = [2.0, 2.5, 3.0]

    staging, result = run_export(
        tmp_path, [sequence_clip(intrinsics=intrinsics)])
    folder = sequence_folder(staging, result)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        assert "intrinsics" not in trajectory.files
        np.testing.assert_array_equal(trajectory["native_intrinsics"],
                                      intrinsics)
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["camera"]["intrinsics_source"] == "unavailable"
    assert meta["camera"]["native_intrinsics_space"] == "unverified"


def test_requested_rgb_requires_verified_geometry(tmp_path):
    with pytest.raises(ValueError, match="image_geometry_unverified"):
        run_export(tmp_path, [sequence_clip()],
                   policy=dict(POLICY, export_color=True))
    assert not list(tmp_path.rglob("record.json"))


def test_verified_rgb_uses_identical_source_rows(tmp_path):
    video = tmp_path / "source.mp4"
    write_video(video, [(20 + index, 100, 200) for index in range(20)])
    video_sha = sha256(video)
    indices = np.asarray([5, 6, 7], dtype=np.int64)
    clip = sequence_clip(
        sha=video_sha, source_indices=indices,
        timestamps=indices.astype(float) / 10.0,
        depth=np.stack([np.full((4, 5), index + 1, dtype=np.float32)
                        for index in indices]),
        image_geometry=verified_receipt())

    staging, result = run_export(
        tmp_path, [clip],
        [{"sample_id": "video_1", "path": str(video),
          "sha256": video_sha}],
        dict(POLICY, export_color=True))
    folder = sequence_folder(staging, result)
    color = np.load(folder / "rgb.npy")
    depth = np.load(folder / "depth.npy")
    assert color.dtype == np.uint8
    assert color.shape == (3, 4, 5, 3)
    for position, source_index in enumerate(indices):
        assert depth[position, 0, 0] == source_index + 1
        assert abs(int(color[position, 0, 0, 0]) - 200) <= 15
        assert abs(int(color[position, 0, 0, 1]) - 100) <= 15
        assert abs(int(color[position, 0, 0, 2]) - (20 + source_index)) <= 15
    record = json.loads((folder / "record.json").read_text())
    assert record["record_color"] is True
    assert "rgb.npy" in record["files"]
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["camera"]["intrinsics_source"] == "unavailable"


def test_dynamic_intrinsics_survive_export(tmp_path):
    intrinsics = np.tile(np.eye(3), (3, 1, 1))
    intrinsics[:, 0, 0] = [100.0, 101.0, 102.0]
    intrinsics[:, 1, 1] = [200.0, 201.0, 202.0]
    intrinsics[:, 0, 2] = [2.0, 2.25, 2.5]

    staging, result = run_export(
        tmp_path, [sequence_clip(intrinsics=intrinsics,
                                 image_geometry=verified_receipt())])
    folder = sequence_folder(staging, result)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        assert trajectory["intrinsics"].dtype == np.float64
        np.testing.assert_array_equal(trajectory["intrinsics"], intrinsics)
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["camera"]["intrinsics_source"] == "trajectory"
    assert "native_intrinsics_space" not in meta["camera"]


def test_invalid_rotation_is_rejected(tmp_path):
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 0] = 2.0
    with pytest.raises(ValueError, match="invalid_camera_rotation"):
        run_export(tmp_path, [sequence_clip(camera_to_world=poses)])
    assert not list(tmp_path.rglob("record.json"))

    reflection = np.tile(np.eye(4), (3, 1, 1))
    reflection[:, 2, 2] = -1.0
    with pytest.raises(ValueError, match="invalid_camera_rotation"):
        run_export(tmp_path / "reflection",
                   [sequence_clip(camera_to_world=reflection)])


def test_no_samples_or_fake_goal_is_written(tmp_path):
    staging, result = run_export(tmp_path, [sequence_clip()])
    folder = sequence_folder(staging, result)
    names = {path.name for path in folder.iterdir()}
    assert "samples.npz" not in names
    assert "goal.json" not in names
    assert "state_goal" not in names
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        assert not {"v", "a", "j"} & set(trajectory.files)


def test_final_record_is_not_written_on_failure(tmp_path):
    clip = sequence_clip(image_geometry=verified_receipt())
    with pytest.raises(ValueError, match="color_source_unavailable"):
        run_export(
            tmp_path, [clip],
            [{"sample_id": "video_1", "path": "/missing/source.mp4",
              "sha256": SHA_A}],
            dict(POLICY, export_color=True))
    folders = list((tmp_path / "dataset").glob("video_*/*"))
    assert folders
    folder = folders[0]
    assert (folder / "depth.npy").is_file()
    assert not (folder / "record.json").exists()


def test_unverified_scale_is_rejected(tmp_path):
    staging, result = run_export(
        tmp_path, [sequence_clip(scale_status="unverified")])
    assert result["counts"]["sequences"] == 0
    assert result["index"]["sequences"] == []
    assert result["rejected_sequences"][0]["reason"] == "unverified_scale"
    assert not list(staging.glob("video_*"))


def test_source_range_mismatch_is_rejected(tmp_path):
    clip = sequence_clip(source_indices=(4, 5, 6))
    clip["source_frame_range"] = [5, 7]
    with pytest.raises(ValueError, match="clip_source_range_mismatch"):
        run_export(tmp_path, [clip])


def test_short_sequence_is_rejected(tmp_path):
    staging, result = run_export(
        tmp_path, [sequence_clip(source_indices=(4,))])
    assert result["counts"]["sequences"] == 0
    assert result["rejected_sequences"][0]["reason"] == "too_few_frames"
    assert not list(staging.glob("video_*"))


def test_sequence_export_honors_frozen_source_splits(tmp_path):
    _, result = run_export(
        tmp_path, [sequence_clip()],
        policy=dict(POLICY, existing_splits={
            "groups": {SHA_A: {"split": "validation"}}}))
    source = result["index"]["sources"][0]
    assert source["video_id"] == SHA_A
    assert source["split"] == "validation"


def test_sequence_identity_is_content_derived():
    first = build_sequence_identity(SHA_A, [4, 6], "window_1", "domain_1")
    same = build_sequence_identity(SHA_A, [4, 6], "window_1", "domain_1")
    other_domain = build_sequence_identity(
        SHA_A, [4, 6], "window_1", "domain_2")
    other_range = build_sequence_identity(SHA_A, [5, 7], "window_1", "domain_1")

    assert first == same
    assert first["rules_version"] == "sequence-export-v1"
    assert first["sequence_id"] != other_domain["sequence_id"]
    assert first["sequence_id"] != other_range["sequence_id"]
    assert first["relative_path"].startswith(f"video_{SHA_A}/sequence_")
    assert first["relative_path"].endswith(
        first["sequence_id"].removeprefix("sequence_"))
