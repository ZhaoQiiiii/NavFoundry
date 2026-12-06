"""Training export: independent reader, shared depth rows and optional RGB."""
import shutil

import cv2
import numpy as np
import pytest

from common.storage.local import sha256
from drone_pipeline.tasks.conversion.dataset_export.managed_bundle_contract import (
    build_clip_identity,
)
from drone_pipeline.tasks.conversion.dataset_export.phase1_dataset import (
    load_phase1_batch,
    write_phase1_training,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
POLICY = {"export_color": False, "history_seconds": 0.5, "pts_tolerance_seconds": 0.04,
          "max_gap_factor": 1.5}


def trajectory(count, start=0.0, fps=10.0):
    times = (start + np.arange(count, dtype=float)) / fps
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.5 * times
    poses[:, 1, 3] = -0.2 * times
    poses[:, 2, 3] = 1.0 + 0.3 * times
    return times, poses


def make_clip(sha=SHA_A, start=0, count=20, fps=10.0, window="window_1",
              domain="domain_1", depth=None, valid=None, source_indices=None,
              scale_status="predicted_metric", intrinsics=None, policy=None):
    policy = policy or POLICY
    if source_indices is None:
        source_indices = np.arange(start, start + count, dtype=np.int64)
    source_indices = np.asarray(source_indices, dtype=np.int64)
    times = source_indices.astype(float) / fps
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, 0, 3] = 0.5 * times
    poses[:, 1, 3] = -0.2 * times
    poses[:, 2, 3] = 1.0 + 0.3 * times
    identity = build_clip_identity(
        {"sha256": sha},
        {"start_frame": int(source_indices[0]),
         "end_frame_exclusive": int(source_indices[-1]) + 1,
         "analysis_window_id": window, "coordinate_domain": domain},
        policy)
    clip = dict(identity, sample_id="video_1", analysis_window_id=window,
                coordinate_domain=domain,
                source_frame_range=[int(source_indices[0]), int(source_indices[-1]) + 1],
                timestamps=times, camera_to_world=poses,
                source_frame_indices=source_indices,
                frame_valid=np.ones(len(times), dtype=bool),
                scale_status=scale_status, shot_start=0,
                depth=np.full((len(times), 4, 5), 2.0, dtype=np.float32)
                if depth is None else np.asarray(depth),
                valid=np.ones((len(times), 4, 5), dtype=bool)
                if valid is None else np.asarray(valid))
    if intrinsics is not None:
        clip["intrinsics"] = np.asarray(intrinsics)
    return clip


def write_video(path, colors, fps=10, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for color in colors:
        writer.write(np.tile(np.asarray(color, dtype=np.uint8), (size[1], size[0], 1)))
    writer.release()


def run_export(tmp_path, clips, sources=None, policy=None):
    staging = tmp_path / "dataset"
    result = write_phase1_training(
        staging,
        sources or [{"sample_id": "video_1", "path": "/input/a.mp4", "sha256": SHA_A}],
        clips, policy or POLICY)
    return staging, result


def test_training_tree_is_grouped_by_source_video(tmp_path):
    clips = [make_clip(SHA_A, 0, 20, window="window_1", domain="domain_1"),
             make_clip(SHA_A, 20, 20, window="window_2", domain="domain_2"),
             make_clip(SHA_B, 0, 20, window="window_1", domain="domain_1")]
    staging, result = run_export(
        tmp_path, clips,
        [{"sample_id": "video_1", "path": "/input/a.mp4", "sha256": SHA_A},
         {"sample_id": "video_2", "path": "/input/b.mp4", "sha256": SHA_B}])
    training = staging / "training"
    manifest = result["manifest"]
    assert manifest["training_eligible"] is False
    assert {row["video_id"] for row in manifest["sources"]} == {SHA_A, SHA_B}
    for row in manifest["clips"]:
        relative = row["relative_path"]
        assert relative.startswith(f"clips/video_{row['video_id']}/{row['clip_id']}")
        depth = training / relative / "depth.npy"
        assert depth.is_file()
        assert np.load(depth).shape == (20, 96, 160)
        assert (training / relative / "samples.npz").is_file()
        assert (training / relative / "trajectory.npz").is_file()
        assert (training / "dataset.json").is_file()
    assert result["counts"]["clips"] == 3
    same_video = [row for row in manifest["clips"] if row["video_id"] == SHA_A]
    splits = {row["split"] for row in same_video}
    assert len(splits) == 1


def test_overlapping_windows_share_depth_rows(tmp_path):
    clip = make_clip(count=30)
    staging, result = run_export(tmp_path, [clip])
    relative = result["manifest"]["clips"][0]["relative_path"]
    training = staging / "training"
    with np.load(training / relative / "samples.npz", allow_pickle=False) as samples:
        frame_indices = samples["frame_indices"]
        assert frame_indices.shape[1] == 9
        assert len(np.unique(frame_indices)) < frame_indices.size
    assert np.load(training / relative / "depth.npy").shape[0] == 30
    batch = load_phase1_batch(training, clip["clip_id"], [0, 1])
    assert batch["depth"].shape == (2, 9, 1, 96, 160)
    assert batch["state_goal"].shape == (2, 25)
    assert batch["sample_ids"].shape == (2,)
    assert np.isfinite(batch["state_goal"]).all()


def test_training_moves_without_reports_or_review(tmp_path):
    staging, result = run_export(tmp_path, [make_clip(count=30)])
    training = staging / "training"
    moved = tmp_path / "moved_training"
    shutil.move(str(training), moved)
    shutil.rmtree(staging)
    batch = load_phase1_batch(moved, result["manifest"]["clips"][0]["clip_id"], [0])
    assert batch["depth"].shape == (1, 9, 1, 96, 160)
    assert not (moved / "reports").exists()
    assert not (moved / "review").exists()


def test_trajectory_quantization_stays_within_tolerance(tmp_path):
    clip = make_clip(count=30)
    clip["camera_to_world"] = clip["camera_to_world"].copy()
    clip["camera_to_world"][:, 0, 3] += 1.23456789
    staging, result = run_export(tmp_path, [clip])
    relative = result["manifest"]["clips"][0]["relative_path"]
    with np.load(staging / "training" / relative / "trajectory.npz",
                allow_pickle=False) as trajectory:
        assert trajectory["camera_to_world"].dtype == np.float32
        assert np.allclose(trajectory["camera_to_world"],
                           clip["camera_to_world"], atol=1e-5)
        assert np.array_equal(trajectory["source_frame_indices"],
                              clip["source_frame_indices"])
        assert trajectory["timestamps"].dtype == np.float64

    from drone_pipeline.tasks.segmentation.phase1_windows import build_phase1_samples
    expected = build_phase1_samples(clip, np.ones(30, dtype=bool), POLICY)
    with np.load(staging / "training" / relative / "samples.npz",
                 allow_pickle=False) as samples:
        assert np.allclose(samples["state_goal"], expected["state_goal"], atol=1e-5)


def test_color_is_absent_by_default_and_rgb_uint8_when_enabled(tmp_path):
    video = tmp_path / "source.mp4"
    write_video(video, [(20 + index, 100, 200) for index in range(25)])
    video_sha = sha256(video)
    clip = make_clip(sha=video_sha, count=25)
    clip["depth"] = np.stack([np.full((4, 5), index + 1, dtype=np.float32)
                              for index in range(25)])
    staging, result = run_export(tmp_path / "default",
                                 [clip], [{"sample_id": "video_1", "path": str(video),
                                           "sha256": video_sha}])
    relative = result["manifest"]["clips"][0]["relative_path"]
    training = staging / "training"
    assert not (training / relative / "color.npy").exists()
    with pytest.raises(ValueError, match="color_not_available"):
        load_phase1_batch(training, clip["clip_id"], [0], include_color=True)

    color_policy = dict(POLICY, export_color=True)
    staging_color, result_color = run_export(
        tmp_path / "color", [clip],
        [{"sample_id": "video_1", "path": str(video), "sha256": video_sha}], color_policy)
    relative_color = result_color["manifest"]["clips"][0]["relative_path"]
    color = np.load(staging_color / "training" / relative_color / "color.npy")
    assert color.dtype == np.uint8
    assert color.shape == (25, 96, 160, 3)
    assert abs(int(color[0, 0, 0, 0]) - 200) <= 15
    assert abs(int(color[0, 0, 0, 1]) - 100) <= 15
    assert abs(int(color[0, 0, 0, 2]) - 20) <= 15
    batch = load_phase1_batch(staging_color / "training", clip["clip_id"], [0],
                              include_color=True)
    assert batch["color"].shape == (1, 9, 3, 96, 160)
    assert batch["color"].dtype == np.uint8


def test_color_and_depth_reference_identical_source_frames(tmp_path):
    video = tmp_path / "source.mp4"
    write_video(video, [(20 + index, 100, 200) for index in range(20)])
    video_sha = sha256(video)
    source_indices = np.arange(5, 15, dtype=np.int64)
    clip = make_clip(sha=video_sha, source_indices=source_indices, count=10)
    clip["depth"] = np.stack([np.full((4, 5), index + 1, dtype=np.float32)
                              for index in source_indices])
    staging, result = run_export(
        tmp_path, [clip],
        [{"sample_id": "video_1", "path": str(video), "sha256": video_sha}],
        dict(POLICY, export_color=True))
    relative = result["manifest"]["clips"][0]["relative_path"]
    depth = np.load(staging / "training" / relative / "depth.npy")
    color = np.load(staging / "training" / relative / "color.npy")
    for position, source_index in enumerate(source_indices):
        assert abs(float(depth[position, 0, 0]) * 20 - (source_index + 1)) < 1e-5
        assert abs(int(color[position, 0, 0, 0]) - 200) <= 15
        assert abs(int(color[position, 0, 0, 2]) - (20 + source_index)) <= 15


def test_unverified_scale_is_not_exported(tmp_path):
    staging, result = run_export(tmp_path, [make_clip(count=30,
                                                      scale_status="unverified")])
    assert result["counts"]["clips"] == 0
    assert result["manifest"]["clips"] == []
    assert result["rejected_clips"][0]["reason"] == "unverified_scale"
    assert not (staging / "training" / "clips").exists()


def test_non_contiguous_source_frames_are_rejected(tmp_path):
    clip = make_clip(source_indices=np.asarray([0, 1, 3, 4, 5], dtype=np.int64),
                     count=5)
    with pytest.raises(ValueError, match="clip_array_mismatch"):
        run_export(tmp_path, [clip])
