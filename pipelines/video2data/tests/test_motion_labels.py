"""相机相对运动标签：方向、时间、稀疏端点与坐标不变性。"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from video2data.common.storage.local import sha256
from video2data.tasks.alignment.camera_pose_estimate.geometry_quality import check_geometry
from video2data.tasks.alignment.camera_pose_estimate.motion_labels import build_motion_labels


def media(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"motion-label-fixture")
    return {"video_path": str(video), "video_sha256": sha256(video),
            "image_size": {"width": 640, "height": 480}, "intrinsics_units": "pixels",
            "source_reference": {"sample_id": "sample", "source_sha256": sha256(video)}}


def matrix(translation=(0.0, 0.0, 0.0), rotation=None):
    value = np.eye(4)
    if rotation is not None:
        value[:3, :3] = rotation
    value[:3, 3] = translation
    return value.tolist()


def geometry(tmp_path, pts, matrices, indices=None, units="pixels", shots=None, windows=None):
    if shots is None:
        indices = indices if indices is not None else list(range(len(matrices)))
        rows = [{"source_frame_index": index, "source_pts_seconds": pts[index], "c2w": value,
                 "position": [value[0][3], value[1][3], value[2][3]],
                 "intrinsics": [500.0, 500.0, 320.0, 240.0]}
                for index, value in zip(indices, matrices)]
        payload = dict(execution="succeeded", origin="vipe_estimated",
                       camera_axes="OpenCV_right_down_forward", pose_format="c2w_4x4",
                       intrinsics_units=units, scale="source_native_unvalidated",
                       metric_ground_truth=False, rows=rows)
        return check_geometry(payload, pts, [], media(tmp_path), {})
    return check_geometry(dict(execution="succeeded", origin="vipe_estimated",
                               camera_axes="OpenCV_right_down_forward", pose_format="c2w_4x4",
                               intrinsics_units=units, scale="source_native_unvalidated",
                               metric_ground_truth=False, shots=shots, rows=[]),
                          pts, windows or [], media(tmp_path), {})


def timeline(count):
    return [index * 0.1 for index in range(count)]


def test_constant_pose_yields_zero_motion(tmp_path):
    pts = [0.0, 0.5, 1.0]
    result = build_motion_labels(geometry(tmp_path, pts, [matrix(), matrix(), matrix()]),
                                 [(0, 1), (0, 2)])
    assert result["label_origin"] == "estimated_camera_motion"
    assert result["action_ground_truth"] is False
    assert len(result["labels"]) == 2
    for label, delta in zip(result["labels"], [0.5, 1.0]):
        assert label["valid"] is True
        np.testing.assert_allclose(label["translation_start_camera"], [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(label["rotation_vector_rad"], [0.0, 0.0, 0.0], atol=1e-12)
        assert label["delta_t"] == pytest.approx(delta)


def test_known_translation_and_rotation(tmp_path):
    rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    pts = [0.0, 1.0]
    result = build_motion_labels(
        geometry(tmp_path, pts, [matrix(), matrix((1.0, 0.0, 0.0), rotation)]), [(0, 1)])
    label = result["labels"][0]
    np.testing.assert_allclose(np.asarray(label["relative_transform"])[:3, :3], rotation, atol=1e-9)
    np.testing.assert_allclose(label["translation_start_camera"], [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(label["rotation_vector_rad"], [0.0, 0.0, np.pi / 2], atol=1e-9)


def test_relative_labels_are_invariant_to_a_common_world_transform(tmp_path):
    pts = timeline(3)
    matrices = [matrix((0.1 * index, 0.0, 0.0)) for index in range(3)]
    transform = np.asarray(matrix((3.0, -2.0, 5.0),
                                  Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix()))
    transformed = [(transform @ np.asarray(value)).tolist() for value in matrices]
    pairs = [(0, 1), (0, 2)]
    first = build_motion_labels(geometry(tmp_path, pts, matrices), pairs)
    second = build_motion_labels(geometry(tmp_path, pts, transformed), pairs)
    for left, right in zip(first["labels"], second["labels"]):
        np.testing.assert_allclose(left["relative_transform"], right["relative_transform"], atol=1e-9)


def test_delta_t_uses_actual_pts_and_sparse_endpoints_are_allowed(tmp_path):
    pts = [0.0, 0.3, 0.7, 1.6]
    matrices = [matrix() for _ in range(4)]
    result = build_motion_labels(geometry(tmp_path, pts, matrices), [(0, 3), (0, 2)])
    label = result["labels"][0]
    assert label["delta_t"] == pytest.approx(1.6)
    assert label["anchor_pts_seconds"] == 0.0 and label["future_pts_seconds"] == 1.6
    assert result["labels"][1]["delta_t"] == pytest.approx(0.7)


def test_missing_intermediate_pose_is_not_invented(tmp_path):
    pts = timeline(30)
    matrices = [matrix() for _ in range(3)]
    result = build_motion_labels(geometry(tmp_path, pts, matrices, indices=[0, 5, 20]),
                                 [(0, 20), (0, 10)])
    assert len(result["labels"]) == 1
    assert result["labels"][0]["future_frame_index"] == 20
    assert result["skipped"] == [{"anchor_frame_index": 0, "future_frame_index": 10,
                                  "reason": "future_pose_missing"}]


def test_pairs_across_trajectory_domains_are_skipped(tmp_path):
    pts = timeline(20)
    windows = [{"window_id": "window_a", "start_frame": 0, "end_frame_exclusive": 10},
               {"window_id": "window_b", "start_frame": 10, "end_frame_exclusive": 20}]
    shots = [
        dict(window_id="window_a", execution="succeeded", intrinsics_units="pixels",
             start_frame=0, end_frame_exclusive=10, rows=[
                 {"source_frame_index": 0, "source_pts_seconds": pts[0], "c2w": matrix(),
                  "position": [0, 0, 0], "intrinsics": [500.0, 500.0, 320.0, 240.0]}]),
        dict(window_id="window_b", execution="succeeded", intrinsics_units="pixels",
             start_frame=10, end_frame_exclusive=20, rows=[
                 {"source_frame_index": 10, "source_pts_seconds": pts[10], "c2w": matrix(),
                  "position": [0, 0, 0], "intrinsics": [500.0, 500.0, 320.0, 240.0]}]),
    ]
    result = build_motion_labels(geometry(tmp_path, pts, [], shots=shots, windows=windows), [(0, 10)])
    assert result["labels"] == []
    assert result["skipped"][0]["reason"] == "cross_domain_pair"


def test_different_intermediate_paths_change_the_future_sequence(tmp_path):
    pts = timeline(4)
    first = [matrix(), matrix((1.0, 0.0, 0.0)), matrix((2.0, 0.0, 0.0)), matrix((3.0, 0.0, 0.0))]
    second = [matrix(), matrix((10.0, 0.0, 0.0)), matrix((20.0, 0.0, 0.0)), matrix((3.0, 0.0, 0.0))]
    pairs = [(0, 1), (0, 2), (0, 3)]
    left = build_motion_labels(geometry(tmp_path, pts, first), pairs)["labels"]
    right = build_motion_labels(geometry(tmp_path, pts, second), pairs)["labels"]
    assert [label["translation_start_camera"] for label in left[:2]] != [
        label["translation_start_camera"] for label in right[:2]]
    np.testing.assert_allclose(left[2]["relative_transform"], right[2]["relative_transform"], atol=1e-9)


def test_native_scale_is_preserved_and_not_metric(tmp_path):
    pts = [0.0, 1.0]
    result = build_motion_labels(geometry(tmp_path, pts, [matrix(), matrix((2.0, 0.0, 0.0))]), [(0, 1)])
    label = result["labels"][0]
    assert label["scale_status"] == "source_native_unvalidated"
    assert label["metric_ground_truth"] is False
    assert label["translation_start_camera"] == [2.0, 0.0, 0.0]
