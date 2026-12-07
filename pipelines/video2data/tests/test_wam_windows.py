"""WAM 窗口边界、稀疏轨迹和按来源分组的 split。"""
import numpy as np
import pytest

from video2data.common.storage.local import sha256
from video2data.tasks.alignment.camera_pose_estimate.geometry_quality import check_geometry
from video2data.tasks.segmentation.wam_windows import assign_source_splits, build_wam_windows


def media(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"wam-window-fixture")
    return {"video_path": str(video), "video_sha256": sha256(video),
            "image_size": {"width": 640, "height": 480}, "intrinsics_units": "pixels",
            "source_reference": {"sample_id": "sample", "source_sha256": sha256(video)}}


def matrix(offset):
    value = np.eye(4)
    value[0, 3] = offset
    return value.tolist()


def geometry(tmp_path, pts, indices, window_id, start, end):
    rows = [{"source_frame_index": index, "source_pts_seconds": pts[index],
             "c2w": matrix(float(offset)), "position": [float(offset), 0.0, 0.0],
             "intrinsics": [500.0, 500.0, 320.0, 240.0]}
            for offset, index in enumerate(indices)]
    window = {"window_id": window_id, "start_frame": start, "end_frame_exclusive": end}
    return check_geometry(dict(execution="succeeded", origin="vipe_estimated",
                               camera_axes="OpenCV_right_down_forward", pose_format="c2w_4x4",
                               intrinsics_units="pixels", scale="source_native_unvalidated",
                               metric_ground_truth=False, window_id=window_id,
                               start_frame=start, end_frame_exclusive=end, rows=rows),
                          pts, [window], media(tmp_path), {})


def sample(pts, windows, excluded=None, boundaries=None):
    return {"sample_id": "sample", "source": {"sha256": "a" * 64},
            "analysis": {"windows": windows},
            "quality": {"pts": pts, "hard_boundaries": boundaries or []},
            "excluded_ranges": excluded or []}


def timeline(count):
    return [index * 0.1 for index in range(count)]


def test_windows_use_actual_pose_rows_and_never_pad_the_tail(tmp_path):
    pts = timeline(16)
    window = {"window_id": "w1", "start_frame": 0, "end_frame_exclusive": 16}
    geometry_result = geometry(tmp_path, pts, list(range(16)), "w1", 0, 16)
    windows = build_wam_windows(sample(pts, [window]), geometry_result,
                                {"history_frames": 4, "future_frames": 8})
    valid = [item for item in windows if item["valid"]]
    assert [item["anchor_frame_index"] for item in valid] == [3, 4, 5, 6, 7]
    for item in valid:
        assert len(item["history_frame_indices"]) == 4
        assert len(item["future_frame_indices"]) == 8
        assert item["anchor_frame_index"] == item["history_frame_indices"][-1]
        assert item["endpoint_frame_index"] == item["future_frame_indices"][-1]
        assert item["training_input_frame_indices"] == item["history_frame_indices"]
        assert item["target_frame_indices"] == item["future_frame_indices"]
        assert item["coordinate_frame_id"] == geometry_result["domains"][0]["coordinate_frame_id"]


def test_short_tail_reports_insufficient_rows_without_padding(tmp_path):
    pts = timeline(10)
    window = {"window_id": "w1", "start_frame": 0, "end_frame_exclusive": 10}
    windows = build_wam_windows(sample(pts, [window]),
                                geometry(tmp_path, pts, list(range(10)), "w1", 0, 10),
                                {"history_frames": 4, "future_frames": 8})
    assert [item["valid"] for item in windows] == [False]
    assert windows[0]["skipped_reason"] == "insufficient_rows"


def test_window_without_a_geometry_domain_is_skipped(tmp_path):
    pts = timeline(30)
    first = {"window_id": "w1", "start_frame": 0, "end_frame_exclusive": 16}
    second = {"window_id": "w2", "start_frame": 16, "end_frame_exclusive": 30}
    windows = build_wam_windows(sample(pts, [first, second]),
                                geometry(tmp_path, pts, list(range(16)), "w1", 0, 16),
                                {"history_frames": 4, "future_frames": 8})
    assert any(item["valid"] for item in windows)
    skipped = [item for item in windows if not item["valid"]]
    assert skipped == [{"schema_version": "wam-window-v1", "valid": False, "sample_id": "sample",
                        "parent_analysis_window_id": "w2", "skipped_reason": "domain_missing"}]


def test_excluded_ranges_skip_overlapping_windows(tmp_path):
    pts = timeline(24)
    window = {"window_id": "w1", "start_frame": 0, "end_frame_exclusive": 24}
    windows = build_wam_windows(
        sample(pts, [window], excluded=[{"start_frame": 0, "end_frame_exclusive": 9}]),
        geometry(tmp_path, pts, list(range(24)), "w1", 0, 24),
        {"history_frames": 4, "future_frames": 8})
    valid = [item for item in windows if item["valid"]]
    assert valid and all(item["history_frame_indices"][0] >= 9 for item in valid)
    assert any(item["valid"] is False and item["skipped_reason"] == "excluded_range" for item in windows)


def test_time_breaks_skip_windows_that_cross_them(tmp_path):
    pts = timeline(31)
    window = {"window_id": "w1", "start_frame": 0, "end_frame_exclusive": 31}
    windows = build_wam_windows(
        sample(pts, [window], boundaries=[{"frame": 8, "reason": "time_reset"}]),
        geometry(tmp_path, pts, list(range(31)), "w1", 0, 31),
        {"history_frames": 4, "future_frames": 8})
    valid = [item for item in windows if item["valid"]]
    assert valid and all(item["history_frame_indices"][0] >= 8 for item in valid)
    assert any(item["valid"] is False and item["skipped_reason"] == "time_break" for item in windows)


def test_source_splits_are_stable_unique_and_frozen():
    groups = [{"group_id": f"g{index}", "sample_ids": [f"s{index}"]} for index in range(10)]
    first = assign_source_splits(groups, seed=7)
    assert assign_source_splits(groups, seed=7) == first
    assert set(first["samples"]) == {f"s{index}" for index in range(10)}
    assert all(info["split"] in {"train", "validation", "test"} for info in first["groups"].values())
    assert first["normalization_scope"] == "train_only"
    frozen = {group_id: {"split": info["split"]} for group_id, info in first["groups"].items()}
    extended = groups + [{"group_id": "new", "sample_ids": ["s_new"]}]
    second = assign_source_splits(extended, seed=7, existing_splits={"groups": frozen})
    for group_id, info in first["groups"].items():
        assert second["groups"][group_id]["split"] == info["split"]


def test_single_video_allows_empty_splits_without_duplication():
    result = assign_source_splits([{"group_id": "only", "sample_ids": ["a"]}])
    assert sum(result["counts"].values()) == 1
    assert len(result["empty_splits"]) == 2
    assert set(result["empty_splits"]) <= {"train", "validation", "test"}


def test_duplicate_samples_or_sources_cannot_cross_groups():
    with pytest.raises(ValueError, match="duplicate_sample_in_source_groups"):
        assign_source_splits([{"group_id": "a", "sample_ids": ["same"]},
                              {"group_id": "b", "sample_ids": ["same"]}])
    with pytest.raises(ValueError, match="duplicate_source_group"):
        assign_source_splits([{"group_id": "a", "sample_ids": ["x"], "source_sha256": "f" * 64},
                              {"group_id": "b", "sample_ids": ["y"], "source_sha256": "f" * 64}])
