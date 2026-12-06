"""Continuous phase-1 clips, nine-frame windows and camera-proxy State-Goal."""
import math

import numpy as np
import pytest

from drone_pipeline.tasks.segmentation.phase1_windows import (
    build_phase1_samples,
    select_frame_indices,
    split_phase1_clips,
)

SHA = "a" * 64


def trajectory(count, fps=10.0, start=0.0):
    times = start + np.arange(count, dtype=float) / fps
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.5 * times
    poses[:, 1, 3] = -0.25 * times
    poses[:, 2, 3] = 1.0 + 0.1 * times
    return times, poses


def shot(window_id="window_1", start=0, end=40, domain="domain_1", fps=10.0,
         start_time=0.0, poses=None, source_indices=None):
    times, default_poses = trajectory(end - start, fps=fps, start=start_time)
    return {
        "analysis_window_id": window_id,
        "coordinate_domain": domain,
        "start_frame": start,
        "end_frame_exclusive": end,
        "camera_to_world": default_poses if poses is None else poses,
        "timestamps": times,
        "source_frame_indices": (np.arange(start, end, dtype=np.int64)
                                 if source_indices is None else source_indices),
        "scale_status": "predicted_metric",
        "execution": "succeeded",
    }


def sample(windows, pts=None):
    return {
        "sample_id": "video_fixture",
        "source": {"sha256": SHA, "path": "/input/video.mp4"},
        "quality": {"pts": list(pts) if pts is not None else []},
        "analysis": {"windows": windows},
    }


def window_record(window_id, start, end, shot_start=0):
    return {"window_id": window_id, "start_frame": start, "end_frame_exclusive": end,
            "shot_start": shot_start}


def test_video_with_three_shots_produces_three_domains():
    shots = [shot("window_1", 0, 20, "domain_1", start_time=0.0),
             shot("window_2", 20, 40, "domain_2", start_time=2.0),
             shot("window_3", 40, 60, "domain_3", start_time=4.0)]
    record = sample([window_record("window_1", 0, 20),
                     window_record("window_2", 20, 40),
                     window_record("window_3", 40, 60)])
    clips = split_phase1_clips(record, {"shots": shots}, {"export_color": False})
    assert len(clips) == 3
    assert [clip["analysis_window_id"] for clip in clips] == [
        "window_1", "window_2", "window_3"]
    assert [clip["coordinate_domain"] for clip in clips] == [
        "domain_1", "domain_2", "domain_3"]
    assert [clip["source_frame_range"] for clip in clips] == [[0, 20], [20, 40], [40, 60]]
    assert len({clip["clip_id"] for clip in clips}) == 3
    for clip in clips:
        assert clip["relative_path"].startswith(f"training/clips/video_{SHA}/")
        assert clip["camera_to_world"].shape[0] == clip["source_frame_range"][1] - clip["source_frame_range"][0]


def test_failure_inside_shot_splits_clip():
    poses = trajectory(100)[1]
    poses[40:50] = np.nan
    record = sample([window_record("window_1", 0, 100)])
    clips = split_phase1_clips(record, {"shots": [shot("window_1", 0, 100, poses=poses)]},
                               {"export_color": False})
    assert [clip["source_frame_range"] for clip in clips] == [[0, 40], [50, 100]]
    assert all(np.isfinite(clip["camera_to_world"]).all() for clip in clips)


def test_time_gap_and_missing_frames_split_domain():
    poses = np.tile(np.eye(4), (8, 1, 1))
    record = sample([window_record("window_1", 0, 9)])
    missing = shot("window_1", 0, 8, start_time=0.0, poses=poses,
                   source_indices=np.asarray([0, 1, 2, 3, 5, 6, 8, 9]))
    clips = split_phase1_clips(record, {"shots": [missing]}, {"export_color": False})
    assert [clip["source_frame_range"] for clip in clips] == [[0, 4], [5, 7], [8, 10]]

    gap_times = np.asarray([0.0, 0.1, 0.2, 0.3, 0.9, 1.0, 1.1, 1.2])
    gap = shot("window_1", 0, 8, start_time=0.0, poses=poses,
               source_indices=np.arange(8))
    gap["timestamps"] = gap_times
    clips = split_phase1_clips(record, {"shots": [gap]}, {"export_color": False})
    assert [clip["source_frame_range"] for clip in clips] == [[0, 4], [4, 8]]


def test_history_never_crosses_inference_domain():
    first = shot("window_1", 0, 40, "domain_1", start_time=0.0)
    second = shot("window_2", 40, 80, "domain_2", start_time=100.0)
    record = sample([window_record("window_1", 0, 40),
                     window_record("window_2", 40, 80)])
    clips = split_phase1_clips(record, {"shots": [first, second]}, {"export_color": False})
    assert len(clips) == 2
    for clip in clips:
        samples = build_phase1_samples(clip, np.ones(len(clip["timestamps"]), dtype=bool),
                                       {"history_seconds": 0.5})
        assert len(samples["state_goal"]) > 0
        assert samples["timestamps"].min() >= clip["timestamps"].min()
        assert samples["frame_indices"].max() < len(clip["timestamps"])
    second_samples = build_phase1_samples(
        clips[1], np.ones(len(clips[1]["timestamps"]), dtype=bool), {"history_seconds": 0.5})
    assert second_samples["timestamps"].min() >= 100.0


def cubic_positions(times):
    positions = np.zeros((len(times), 4, 4))
    positions[:, :3, :3] = np.eye(3)
    positions[:, 3, 3] = 1.0
    t = times
    positions[:, 0, 3] = 0.5 * t + 0.2 * t ** 2 + 0.05 * t ** 3
    positions[:, 1, 3] = -0.3 * t + 0.1 * t ** 2
    positions[:, 2, 3] = 0.7 * t - 0.05 * t ** 2
    return positions


def test_cubic_trajectory_recovers_local_derivatives():
    times = np.arange(40, dtype=float) / 10.0
    poses = cubic_positions(times)
    record = {"camera_to_world": poses, "timestamps": times,
              "source_frame_indices": np.arange(40), "clip_id": "clip_" + "b" * 24}
    samples = build_phase1_samples(record, np.ones(40, dtype=bool), {"history_seconds": 0.5})
    assert len(samples["state_goal"]) > 0
    row = 0
    now = samples["timestamps"][row, 0]
    state = samples["state_goal"][row]
    expected_v = np.asarray([0.5 + 0.4 * now + 0.15 * now ** 2,
                             -0.3 + 0.2 * now, 0.7 - 0.1 * now])
    expected_a = np.asarray([0.4 + 0.3 * now, 0.2, -0.1])
    expected_j = np.asarray([0.3, 0.0, 0.0])
    assert np.allclose(state[0:3], 0.0, atol=1e-6)
    assert np.allclose(state[3:6], expected_v, atol=1e-4)
    assert np.allclose(state[6:9], expected_a, atol=1e-4)
    assert np.allclose(state[9:12], expected_j, atol=1e-4)
    assert np.allclose(state[16:19], cubic_positions(np.asarray([now + 1.6]))[0, :3, 3]
                       - cubic_positions(np.asarray([now]))[0, :3, 3], atol=1e-4)


def test_quaternion_is_camera_to_world_wxyz():
    angle = math.pi / 2
    rotation = np.asarray([[1.0, 0.0, 0.0],
                           [0.0, math.cos(angle), -math.sin(angle)],
                           [0.0, math.sin(angle), math.cos(angle)]])
    times = np.arange(30, dtype=float) / 10.0
    poses = np.tile(np.eye(4), (30, 1, 1))
    poses[:, :3, :3] = rotation
    record = {"camera_to_world": poses, "timestamps": times,
              "source_frame_indices": np.arange(30), "clip_id": "clip_" + "c" * 24}
    samples = build_phase1_samples(record, np.ones(30, dtype=bool), {"history_seconds": 0.5})
    q = samples["state_goal"][0, 12:16]
    expected = np.asarray([math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0])
    assert q[0] >= 0
    assert np.allclose(q, expected, atol=1e-5)
    assert np.allclose(samples["state_goal"][0, 19:25], 0.0, atol=1e-6)


def test_irregular_pts_select_unique_nine_frames():
    times = np.asarray([0.0, 0.18, 0.22, 0.42, 0.58, 0.8, 0.99, 1.2, 1.39, 1.6,
                        1.81, 2.0, 2.21, 2.4, 2.61, 2.8, 3.0])
    poses = cubic_positions(times)
    record = {"camera_to_world": poses, "timestamps": times,
              "source_frame_indices": np.arange(len(times)), "clip_id": "clip_" + "d" * 24}
    samples = build_phase1_samples(record, np.ones(len(times), dtype=bool),
                                   {"history_seconds": 0.5, "pts_tolerance_seconds": 0.04})
    assert len(samples["state_goal"]) > 0
    for indices, actual in zip(samples["frame_indices"], samples["timestamps"]):
        assert len(set(indices.tolist())) == 9
        assert np.all(np.diff(indices) > 0)
        targets = actual[0] + np.arange(9) * 0.2
        assert np.all(np.abs(actual - targets) <= 0.04)


def test_select_frame_indices_prefers_earlier_on_equal_distance():
    times = np.asarray([0.0, 0.18, 0.22, 0.5])
    assert select_frame_indices(times, np.asarray([0.2])).tolist() == [1]


@pytest.mark.parametrize("fps", [10.0, 25.0, 30.0])
def test_tail_and_history_shortage_reject_without_fabricating(fps):
    times, poses = trajectory(30, fps=fps)
    record = {"camera_to_world": poses, "timestamps": times,
              "source_frame_indices": np.arange(30), "clip_id": "clip_" + "e" * 24}
    samples = build_phase1_samples(record, np.ones(30, dtype=bool),
                                   {"history_seconds": 2.0})
    assert len(samples["state_goal"]) == 0
    assert samples["counts"]["kept"] == 0
    assert any(row["reason"] == "insufficient_history" for row in samples["rejections"])

    short_times, short_poses = trajectory(10, fps=fps)
    short = {"camera_to_world": short_poses, "timestamps": short_times,
             "source_frame_indices": np.arange(10), "clip_id": "clip_" + "f" * 24}
    samples = build_phase1_samples(short, np.ones(10, dtype=bool), {"history_seconds": 0.5})
    assert len(samples["state_goal"]) == 0
    assert samples["counts"]["kept"] == 0


def test_nonfinite_referenced_depth_rejects_window():
    times, poses = trajectory(40)
    record = {"camera_to_world": poses, "timestamps": times,
              "source_frame_indices": np.arange(40), "clip_id": "clip_" + "1" * 24}
    frame_valid = np.ones(40, dtype=bool)
    frame_valid[15] = False
    samples = build_phase1_samples(record, frame_valid, {"history_seconds": 0.5})
    assert len(samples["state_goal"]) > 0
    assert not np.any(samples["frame_indices"] == 15)
    assert any(row["reason"] == "invalid_referenced_frame" for row in samples["rejections"])


def test_duplicate_or_nonfinite_times_are_invalid():
    poses = np.tile(np.eye(4), (3, 1, 1))
    duplicate = {"camera_to_world": poses, "timestamps": np.asarray([0.0, 0.0, 0.1]),
                 "source_frame_indices": np.arange(3)}
    with pytest.raises(ValueError, match="invalid_state_inputs"):
        build_phase1_samples(duplicate, np.ones(3, dtype=bool), {})
    nonfinite = {"camera_to_world": poses, "timestamps": np.asarray([0.0, np.nan, 0.1]),
                 "source_frame_indices": np.arange(3)}
    with pytest.raises(ValueError, match="invalid_state_inputs"):
        build_phase1_samples(nonfinite, np.ones(3, dtype=bool), {})
    bad_mask = {"camera_to_world": poses, "timestamps": np.asarray([0.0, 0.1, 0.2]),
                "source_frame_indices": np.arange(3)}
    with pytest.raises(ValueError, match="invalid_frame_valid_shape"):
        build_phase1_samples(bad_mask, np.ones(2, dtype=bool), {})
