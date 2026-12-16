"""几何质量检查：数值/时间/窗口边界与证据适用性。"""
import json
from pathlib import Path

import numpy as np
import pytest

from video2data.shared.storage.local import atomic_json, sha256
from video2data.core.stages.vipe import geometry_quality
from video2data.core.stages.vipe.geometry_quality import (
    check_geometry,
    correspondence_evidence,
    image_correspondence,
    shot_geometry,
)

INTRINSICS = [500.0, 500.0, 960.0, 540.0]


def standard_media(tmp_path, units="pixels", width=1920, height=1080):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"isolated-video-fixture")
    digest = sha256(video)
    return {"video_path": str(video), "video_sha256": digest,
            "image_size": {"width": width, "height": height},
            "intrinsics_units": units,
            "source_reference": {"sample_id": "sample", "source_sha256": digest}}


def pose_rows(pts, indices, step=0.1, intrinsics=INTRINSICS):
    rows = []
    for offset, index in enumerate(indices):
        c2w = np.eye(4)
        c2w[0, 3] = offset * step
        rows.append({"source_frame_index": index,
                     "source_pts_seconds": pts[index] if index < len(pts) else 0.0,
                     "c2w": c2w.tolist(), "position": c2w[:3, 3].tolist(),
                     "intrinsics": list(intrinsics)})
    return rows


def trajectory(rows, **overrides):
    payload = dict(execution="succeeded", origin="vipe_estimated",
                   camera_axes="OpenCV_right_down_forward", pose_format="c2w_4x4",
                   intrinsics_units="pixels", scale="source_native_unvalidated",
                   metric_ground_truth=False, rows=rows)
    payload.update(overrides)
    return payload


def timeline(count):
    return [index * 0.1 for index in range(count)]


def test_rejects_nonfinite_pose_and_invalid_rotation(tmp_path):
    pts = timeline(3)
    rows = pose_rows(pts, [0, 1, 2])
    rows[0]["c2w"][0][0] = float("nan")
    result = check_geometry(trajectory(rows), pts, [], standard_media(tmp_path), {})
    assert result["status"] == "rejected"
    assert "nonfinite_pose" in result["domains"][0]["checks"]["errors"]

    rows = pose_rows(pts, [0, 1, 2])
    rows[1]["c2w"][0][0] = -1.0
    result = check_geometry(trajectory(rows), pts, [], standard_media(tmp_path), {})
    assert "rotation_matrix_invalid" in result["domains"][0]["checks"]["errors"]

    rows = pose_rows(pts, [0, 1, 2])
    rows[2]["c2w"][3] = [0.0, 0.0, 1.0, 1.0]
    result = check_geometry(trajectory(rows), pts, [], standard_media(tmp_path), {})
    assert "pose_homogeneous_invalid" in result["domains"][0]["checks"]["errors"]

    rows = pose_rows(pts, [0, 1, 2], intrinsics=[0.0, 500.0, 960.0, 540.0])
    result = check_geometry(trajectory(rows), pts, [], standard_media(tmp_path), {})
    assert "focal_invalid" in result["domains"][0]["checks"]["errors"]


def test_rejects_duplicate_out_of_order_and_out_of_range_indices(tmp_path):
    pts = timeline(5)
    for indices, code in [([0, 0], "pose_frame_index_not_increasing"),
                          ([4, 2], "pose_frame_index_not_increasing"),
                          ([0, 9], "pose_frame_index_out_of_range")]:
        result = check_geometry(trajectory(pose_rows(pts, indices)), pts, [],
                                standard_media(tmp_path), {})
        assert result["status"] == "rejected"
        assert code in result["domains"][0]["checks"]["errors"]


def test_rejects_mismatched_or_non_increasing_pts(tmp_path):
    pts = timeline(5)
    rows = pose_rows(pts, [0, 1, 3, 4])
    rows[1]["source_pts_seconds"] = 9.0
    result = check_geometry(trajectory(rows), pts, [], standard_media(tmp_path), {})
    assert "pose_pts_mismatch" in result["domains"][0]["checks"]["errors"]

    pts = [0.0, 0.1, 0.2, 0.1, 0.2]
    result = check_geometry(trajectory(pose_rows(pts, [0, 1, 3, 4])), pts, [],
                            standard_media(tmp_path), {})
    assert "pts_not_increasing" in result["domains"][0]["checks"]["errors"]

    pts = [0.0, 0.1, float("nan"), 0.3]
    result = check_geometry(trajectory(pose_rows(pts, [0, 1])), pts, [],
                            standard_media(tmp_path), {})
    assert "nonfinite_pts" in result["domains"][0]["checks"]["errors"]


def test_keeps_sparse_rows_and_marks_numeric_only_as_needs_review(tmp_path):
    pts = timeline(30)
    result = check_geometry(trajectory(pose_rows(pts, [0, 5, 20])), pts, [],
                            standard_media(tmp_path), {})
    domain = result["domains"][0]
    assert domain["status"] == "accepted"
    assert domain["checks"]["row_count"] == 3
    assert domain["checks"]["coverage_ratio"] == pytest.approx(3 / 21)
    assert result["status"] == "needs_review"
    assert result["independent_evidence"]["status"] in {"not_applicable", "not_available"}
    assert result["strict_eligible"] is False
    assert result["physical_accuracy"] == "not_verified"


def test_each_analysis_window_gets_its_own_domain(tmp_path):
    pts = timeline(20)
    windows = [
        {"window_id": "window_a", "start_frame": 0, "end_frame_exclusive": 10},
        {"window_id": "window_b", "start_frame": 10, "end_frame_exclusive": 20},
    ]
    shots = [
        dict(window_id="window_a", execution="succeeded", intrinsics_units="pixels",
             start_frame=0, end_frame_exclusive=10, rows=pose_rows(pts, [0, 5])),
        dict(window_id="window_b", execution="succeeded", intrinsics_units="pixels",
             start_frame=10, end_frame_exclusive=20, rows=pose_rows(pts, [10, 15])),
    ]
    result = check_geometry(trajectory([], shots=shots), pts, windows,
                            standard_media(tmp_path), {})
    assert len(result["domains"]) == 2
    assert [domain["window_id"] for domain in result["domains"]] == ["window_a", "window_b"]
    assert len({domain["coordinate_frame_id"] for domain in result["domains"]}) == 2


def test_normalized_and_pixel_intrinsics_resolve_to_same_pixels(tmp_path):
    pts = timeline(3)
    normalized_rows = pose_rows(pts, [0, 1, 2], intrinsics=[0.5, 0.5, 0.5, 0.5])
    normalized = check_geometry(
        trajectory(normalized_rows, intrinsics_units="normalized_by_source_width_height"),
        pts, [], standard_media(tmp_path, units="normalized_by_source_width_height", width=1920, height=1080), {})
    pixel_rows = pose_rows(pts, [0, 1, 2], intrinsics=[960.0, 540.0, 960.0, 540.0])
    pixels = check_geometry(trajectory(pixel_rows), pts, [],
                            standard_media(tmp_path, units="pixels", width=1920, height=1080), {})
    assert normalized["domains"][0]["intrinsics"]["pixels"] == [960.0, 540.0, 960.0, 540.0]
    assert pixels["domains"][0]["intrinsics"]["pixels"] == [960.0, 540.0, 960.0, 540.0]


def test_unknown_intrinsics_units_do_not_default_to_pixels(tmp_path):
    pts = timeline(3)
    rows = pose_rows(pts, [0, 1, 2])
    media = standard_media(tmp_path, units="unknown")
    result = check_geometry(trajectory(rows, intrinsics_units=None), pts, [], media, {})
    domain = result["domains"][0]
    assert "intrinsics_units_unknown" in domain["missing"]
    assert domain["intrinsics"]["pixels"] is None
    assert result["independent_evidence"]["status"] == "not_available"
    assert result["status"] == "needs_review"


def build_bundle(tmp_path, units="normalized_by_source_width_height", tamper=False):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    video = tmp_path / "source.mp4"
    video.write_bytes(b"bundle-source-video")
    shots = ([{"execution": "succeeded", "intrinsics_units": units}]
             if units else [])
    row = {"sample_id": "sample",
           "source": {"path": str(video), "sha256": sha256(video)},
           "quality": {"stream": {"width": 1920, "height": 1080}},
           "vipe": {"execution": "succeeded" if units else "not_applicable",
                    "shots": shots}}
    samples = bundle / "samples.jsonl"
    samples.write_text(json.dumps(row) + "\n", encoding="utf-8")
    atomic_json(bundle / "dataset_manifest.json",
                {"sample_manifest_sha256": sha256(samples), "dataset_version": "review_test"})
    before = {path.name: sha256(path) for path in bundle.iterdir() if path.is_file()}
    if tamper:
        samples.write_text(json.dumps(dict(row, sample_id="other")) + "\n", encoding="utf-8")
    return bundle, video, before


def test_bundle_recovers_units_and_image_size(tmp_path):
    bundle, video, before = build_bundle(tmp_path)
    pts = timeline(3)
    rows = pose_rows(pts, [0, 1, 2], intrinsics=[0.5, 0.5, 0.5, 0.5])
    media = {"bundle_dir": str(bundle), "sample_id": "sample"}
    result = check_geometry(trajectory(rows, intrinsics_units=None), pts, [], media, {})
    domain = result["domains"][0]
    assert domain["intrinsics"]["units"] == "normalized_by_source_width_height"
    assert domain["intrinsics"]["pixels"] == [960.0, 540.0, 960.0, 540.0]
    assert result["media"]["video"]["sha256"] == sha256(video)
    after = {path.name: sha256(path) for path in bundle.iterdir() if path.is_file()}
    assert after == before


def test_bundle_digest_mismatch_returns_missing_without_defaulting(tmp_path):
    bundle, _, _ = build_bundle(tmp_path, tamper=True)
    pts = timeline(3)
    rows = pose_rows(pts, [0, 1, 2], intrinsics=[0.5, 0.5, 0.5, 0.5])
    result = check_geometry(trajectory(rows, intrinsics_units=None), pts, [],
                            {"bundle_dir": str(bundle), "sample_id": "sample"}, {})
    domain = result["domains"][0]
    assert "bundle_manifest_digest_mismatch" in domain["missing"]
    assert "intrinsics_units_unknown" in domain["missing"]
    assert domain["intrinsics"]["pixels"] is None


def test_video_hash_mismatch_disables_independent_evidence(tmp_path, monkeypatch):
    pts = timeline(3)
    rows = pose_rows(pts, [0, 1, 2])
    media = standard_media(tmp_path)
    media["video_sha256"] = "0" * 64
    monkeypatch.setattr(geometry_quality, "image_correspondence",
                        lambda *args, **kwargs: {"status": "supported", "reason": None})
    result = check_geometry(trajectory(rows), pts, [], media, {})
    assert "video_hash_mismatch" in result["missing"]
    assert result["independent_evidence"]["status"] == "not_available"
    assert result["status"] == "needs_review"


def test_validate_media_keeps_frame_map_rows_and_requires_mapping_for_clips(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"clip-fixture")
    digest = sha256(video)
    media = {"video_path": str(video), "video_sha256": digest,
             "image_size": {"width": 10, "height": 10}, "intrinsics_units": "pixels",
             "source_reference": {"sample_id": "s", "source_sha256": digest},
             "clip": True,
             "frame_map": [{"source_frame_index": 0, "local_frame_index": 5},
                           {"source_frame_index": 1, "local_frame_index": 7}]}
    summary, missing = geometry_quality.validate_media(media)
    assert summary["frame_map"] == media["frame_map"]
    assert missing == []
    without_map = dict(media)
    without_map.pop("frame_map")
    summary, missing = geometry_quality.validate_media(without_map)
    assert summary["frame_map"] is None
    assert "frame_mapping_missing" in missing


def test_read_frames_uses_source_to_local_mapping(monkeypatch):
    captured = {}

    class FakeCapture:
        def __init__(self, *args):
            captured["capture"] = self
            self.indices = []

        def isOpened(self):
            return True

        def set(self, prop, value):
            self.indices.append(value)
            return True

        def read(self):
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(geometry_quality.cv2, "VideoCapture", FakeCapture)
    rows = [{"source_frame_index": 0, "c2w": np.eye(4).tolist()},
            {"source_frame_index": 1, "c2w": np.eye(4).tolist()}]
    frame_map = [{"source_frame_index": 0, "local_frame_index": 5},
                 {"source_frame_index": 1, "local_frame_index": 7}]
    frames = geometry_quality._read_frames("video.mp4", [(rows[0], rows[1])], frame_map)
    assert len(frames) == 1
    assert captured["capture"].indices == [5, 7]


def test_shot_level_metadata_is_preserved(tmp_path):
    pts = timeline(6)
    windows = [{"window_id": "w1", "start_frame": 0, "end_frame_exclusive": 6}]
    shot = dict(window_id="w1", execution="succeeded", intrinsics_units="pixels",
                start_frame=0, end_frame_exclusive=6, origin="vipe_estimated",
                camera_axes="OpenCV_right_down_forward", pose_format="c2w_4x4",
                scale="source_native_unvalidated", metric_ground_truth=False,
                rows=pose_rows(pts, [0, 3]))
    result = check_geometry(dict(execution="succeeded", shots=[shot], rows=[]),
                            pts, windows, standard_media(tmp_path), {})
    domain = result["domains"][0]
    assert domain["camera_axes"] == "OpenCV_right_down_forward"
    assert domain["scale_status"] == "source_native_unvalidated"
    assert domain["metric_ground_truth"] is False


def test_independent_windows_get_distinct_scale_domains(tmp_path):
    pts = timeline(20)
    windows = [{"window_id": "a", "start_frame": 0, "end_frame_exclusive": 10},
               {"window_id": "b", "start_frame": 10, "end_frame_exclusive": 20}]
    shots = [
        dict(window_id="a", execution="succeeded", intrinsics_units="pixels",
             start_frame=0, end_frame_exclusive=10, origin="vipe_estimated",
             scale="source_native_unvalidated", rows=pose_rows(pts, [0, 5])),
        dict(window_id="b", execution="succeeded", intrinsics_units="pixels",
             start_frame=10, end_frame_exclusive=20, origin="vipe_estimated",
             scale="source_native_unvalidated", rows=pose_rows(pts, [10, 15])),
    ]
    result = check_geometry(dict(execution="succeeded", shots=shots, rows=[]),
                            pts, windows, standard_media(tmp_path), {})
    assert len({domain["scale_domain_id"] for domain in result["domains"]}) == 2


def test_correspondence_evidence_decisions():
    assert correspondence_evidence({"matches": 5, "inliers": 0, "inlier_ratio": 0,
                                    "sampson_median_px": None}, {})["reason"] == "insufficient_matches"
    assert correspondence_evidence({"matches": 100, "inliers": 10, "inlier_ratio": 0.1,
                                    "sampson_median_px": 5.0}, {})["reason"] == "dynamic_content"
    supported = correspondence_evidence({"matches": 100, "inliers": 80, "inlier_ratio": 0.8,
                                         "sampson_median_px": 1.0}, {})
    assert supported["status"] == "supported"


def test_image_correspondence_marks_pure_rotation_not_applicable(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("matching must not run without parallax")
    monkeypatch.setattr("video2data.core.stages.vipe.geometry_quality._match_pair", forbidden)
    pts = timeline(3)
    rows = pose_rows(pts, [0, 1, 2], step=0.0)
    evidence = image_correspondence(str(tmp_path / "video.mp4"), rows, INTRINSICS, {})
    assert evidence["status"] == "not_applicable"
    assert evidence["reason"] == "low_parallax"


def test_shot_geometry_builds_one_window_contract():
    row = {"sample_id": "sample",
           "quality": {"stream": {"width": 100, "height": 80}, "pts": [0.0]},
           "analysis": {"windows": [{"window_id": "window_1", "start_frame": 0,
                                     "end_frame_exclusive": 1}]}}
    source = {"sha256": "a" * 64}
    missing = shot_geometry(row, source, {"intrinsics": None}, "window_1")
    assert missing == {"status": "needs_review",
                       "reason": "intrinsics_unavailable",
                       "domains": [], "checks": {}}
    prediction = {
        "intrinsics": np.asarray([[[500.0, 0.0, 50.0],
                                   [0.0, 500.0, 40.0],
                                   [0.0, 0.0, 1.0]]]),
        "camera_to_world": np.asarray([np.eye(4)]),
        "source_frame_indices": np.asarray([0]),
        "timestamps": np.asarray([0.0]),
        "scale_status": "predicted_metric",
    }
    result = shot_geometry(row, source, prediction, "window_1")
    assert result["domains"][0]["window_id"] == "window_1"
    assert result["status"] in {"needs_review", "checked"}
    assert result["domains"][0]["intrinsics"]["pixels"] == [500.0, 500.0, 50.0, 40.0]
