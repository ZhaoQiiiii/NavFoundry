"""Continuous sequence clips: boundaries, identity and no training windows."""
import numpy as np
import pytest

from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    build_sequence_identity,
)
from video2data.tasks.segmentation.sequence_clips import split_sequence_clips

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


def sample(windows):
    return {
        "sample_id": "video_fixture",
        "source": {"sha256": SHA, "path": "/input/video.mp4"},
        "quality": {"pts": []},
        "analysis": {"windows": windows},
    }


def window_record(window_id, start, end):
    return {"window_id": window_id, "start_frame": start,
            "end_frame_exclusive": end}


def test_missing_frames_split_sequences():
    poses = np.tile(np.eye(4), (8, 1, 1))
    record = sample([window_record("window_1", 0, 9)])
    missing = shot("window_1", 0, 8, poses=poses,
                   source_indices=np.asarray([0, 1, 2, 3, 5, 6, 8, 9]))
    clips = split_sequence_clips(record, {"shots": [missing]}, {})
    assert [clip["source_frame_range"] for clip in clips] == [
        [0, 4], [5, 7], [8, 10]]
    assert [clip["row_range"] for clip in clips] == [[0, 4], [4, 6], [6, 8]]
    assert clips[1]["start_reason"] == "missing_source_frame"
    assert clips[1]["end_reason"] == "missing_source_frame"


def test_time_gap_and_failure_ranges_preserve_boundaries():
    poses = np.tile(np.eye(4), (8, 1, 1))
    gap_times = np.asarray([0.0, 0.1, 0.2, 0.3, 0.9, 1.0, 1.1, 1.2])
    gap = shot("window_1", 0, 8, poses=poses,
               source_indices=np.arange(8))
    gap["timestamps"] = gap_times
    record = sample([window_record("window_1", 0, 8)])
    clips = split_sequence_clips(record, {"shots": [gap]}, {})
    assert [clip["source_frame_range"] for clip in clips] == [[0, 4], [4, 8]]
    assert clips[1]["start_reason"] == "time_gap"

    finite = shot("window_1", 0, 10)
    finite["failure_ranges"] = [{"start_frame": 3, "end_frame_exclusive": 6}]
    record = sample([window_record("window_1", 0, 10)])
    clipped = split_sequence_clips(record, {"shots": [finite]}, {})
    assert [clip["source_frame_range"] for clip in clipped] == [
        [0, 3], [3, 6], [6, 10]]
    assert clipped[1]["start_reason"] == "model_failure"
    assert clipped[1]["end_reason"] == "model_failure"
    assert len(clipped[1]["timestamps"]) == 3

    poses = trajectory(10)[1]
    poses[4:6] = np.nan
    broken = shot("window_1", 0, 10, poses=poses)
    clips = split_sequence_clips(record, {"shots": [broken]}, {})
    assert [clip["source_frame_range"] for clip in clips] == [[0, 4], [6, 10]]
    assert all(np.isfinite(clip["camera_to_world"]).all() for clip in clips)


def test_split_shot_preserves_shot_start():
    window = dict(window_record("window_1", 4, 7), shot_start=2)
    clips = split_sequence_clips(
        sample([window]), {"shots": [shot("window_1", 4, 7)]}, {})
    assert len(clips) == 1
    assert clips[0]["shot_start"] == 2


def test_analysis_domains_never_merge():
    first = shot("window_1", 0, 5, "domain_1", start_time=0.0)
    second = shot("window_2", 5, 10, "domain_2", start_time=100.0)
    record = sample([window_record("window_1", 0, 5),
                     window_record("window_2", 5, 10)])
    clips = split_sequence_clips(record, {"shots": [first, second]}, {})
    assert [clip["analysis_window_id"] for clip in clips] == [
        "window_1", "window_2"]
    assert [clip["coordinate_domain"] for clip in clips] == [
        "domain_1", "domain_2"]
    assert [clip["source_frame_range"] for clip in clips] == [[0, 5], [5, 10]]
    assert len({clip["sequence_id"] for clip in clips}) == 2


def test_split_identity_matches_writer_identity():
    record = sample([window_record("window_1", 4, 7)])
    clips = split_sequence_clips(
        record, {"shots": [shot("window_1", 4, 7, "domain_1")]}, {})
    assert len(clips) == 1
    clip = clips[0]
    identity = build_sequence_identity(
        SHA, clip["source_frame_range"], "window_1", "domain_1")
    assert clip["video_id"] == SHA
    assert clip["sequence_id"] == identity["sequence_id"]
    assert clip["relative_path"] == identity["relative_path"]
    assert "training" not in clip["relative_path"]


def test_review_range_rejection_marks_less_than_two_frames():
    from video2data.tasks.segmentation.clip_policy import review_range_rejection

    assert review_range_rejection(30, 31) == "too_short"
    assert review_range_rejection(30, 30) == "too_short"
    assert review_range_rejection(30, 32) is None


def test_split_exposes_single_frame_tail_for_managed_rejection():
    from video2data.tasks.segmentation.clip_policy import review_range_rejection

    record = sample([window_record("window_1", 0, 6)])
    source_indices = np.asarray([0, 1, 2, 3, 5])
    times = source_indices.astype(float) / 10.0
    poses = np.tile(np.eye(4), (len(source_indices), 1, 1))
    shots = [{"analysis_window_id": "window_1", "coordinate_domain": "domain_1",
              "start_frame": 0, "end_frame_exclusive": 6,
              "camera_to_world": poses, "timestamps": times,
              "source_frame_indices": source_indices,
              "scale_status": "predicted_metric", "execution": "succeeded"}]
    clips = split_sequence_clips(record, {"shots": shots}, {})
    assert [clip["source_frame_range"] for clip in clips] == [[0, 4], [5, 6]]
    assert review_range_rejection(*clips[1]["source_frame_range"]) == "too_short"


def coverage_windows(*ranges):
    return [window_record(f"window_{index}", start, end)
            for index, (start, end) in enumerate(ranges)]


def test_coverage_accepts_materialized_and_skipped_ranges():
    from video2data.tasks.evaluation.manifest_validate.video import (
        validate_segmentation_coverage,
    )

    validate_segmentation_coverage(
        10, [{"start_frame": 0, "end_frame_exclusive": 9}],
        [{"analysis_window_id": "window_1", "start_frame": 9,
          "end_frame_exclusive": 10, "reason": "too_short"}],
        coverage_windows((0, 9), (9, 10)))


def test_coverage_requires_full_materialization_without_skipped_ranges():
    from video2data.tasks.evaluation.manifest_validate.video import (
        validate_segmentation_coverage,
    )

    validate_segmentation_coverage(
        10, [{"start_frame": 0, "end_frame_exclusive": 10}], [],
        coverage_windows((0, 10)))
    with pytest.raises(ValueError, match="segmentation_coverage_mismatch"):
        validate_segmentation_coverage(
            10, [{"start_frame": 0, "end_frame_exclusive": 9}], [],
            coverage_windows((0, 10)))


def test_coverage_rejects_duplicate_or_overlapping_ranges():
    from video2data.tasks.evaluation.manifest_validate.video import (
        validate_segmentation_coverage,
    )

    with pytest.raises(ValueError, match="segmentation_coverage_mismatch"):
        validate_segmentation_coverage(
            10, [{"start_frame": 0, "end_frame_exclusive": 10},
                 {"start_frame": 5, "end_frame_exclusive": 10}], [],
            coverage_windows((0, 10)))
    with pytest.raises(ValueError, match="segmentation_coverage_mismatch"):
        validate_segmentation_coverage(
            10, [{"start_frame": 0, "end_frame_exclusive": 10}],
            [{"analysis_window_id": "window_1", "start_frame": 9,
              "end_frame_exclusive": 10, "reason": "too_short"}],
            coverage_windows((0, 10), (9, 10)))


def test_coverage_rejects_forged_or_mismatched_skipped_ranges():
    from video2data.tasks.evaluation.manifest_validate.video import (
        validate_segmentation_coverage,
    )

    with pytest.raises(ValueError, match="segmentation_coverage_mismatch"):
        validate_segmentation_coverage(
            10, [{"start_frame": 0, "end_frame_exclusive": 8}],
            [{"analysis_window_id": "window_1", "start_frame": 8,
              "end_frame_exclusive": 10, "reason": "too_short"}],
            coverage_windows((0, 8), (8, 10)))
    with pytest.raises(ValueError, match="segmentation_coverage_mismatch"):
        validate_segmentation_coverage(
            10, [{"start_frame": 0, "end_frame_exclusive": 9}],
            [{"analysis_window_id": "window_1", "start_frame": 9,
              "end_frame_exclusive": 10, "reason": "too_short"}],
            coverage_windows((0, 9), (8, 10)))
    with pytest.raises(ValueError, match="segmentation_coverage_mismatch"):
        validate_segmentation_coverage(
            10, [{"start_frame": 0, "end_frame_exclusive": 9}],
            [{"analysis_window_id": "window_1", "start_frame": 9,
              "end_frame_exclusive": 10, "reason": "unknown"}],
            coverage_windows((0, 9), (9, 10)))
