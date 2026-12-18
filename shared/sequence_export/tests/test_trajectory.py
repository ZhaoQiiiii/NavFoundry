import numpy as np
import pytest
from shared.sequence_export.trajectory import (
    build_trajectory_payload, trajectory_view,
)


def test_payload_returns_world_z_up_and_body_basis():
    meta = {
        "pose_subject": "body",
        "subject_axes": "flu_x_forward_y_left_z_up",
        "reference_axes": "simulator_world_z_up",
        "world_from_sequence": [
            [0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    }
    p = np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)
    q = np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))
    payload = build_trajectory_payload(
        meta, p, q, np.asarray([0.0, 0.1, 0.2]))
    assert set(payload) == {
        "positions", "velocities", "quaternions", "subject_basis", "view"}
    assert payload["positions"][0] == [0.0, 0.0, 0.0]
    assert payload["positions"][-1] == [0.0, 2.0, 0.0]
    assert payload["subject_basis"]["forward"] == [1.0, 0.0, 0.0]
    assert payload["view"]["target"] == [0.0, 1.0, 0.0]
    assert payload["view"]["yaw"] == pytest.approx(-np.pi / 2)
    assert payload["view"]["pitch"] == 0.35
    assert payload["view"]["span"] > 0


def test_payload_legacy_camera_fallback_applies_once_and_handles_single_frame():
    meta = {
        "pose_subject": "camera",
        "subject_axes": "OpenCV_right_down_forward",
        "reference_axes": "unspecified",
        "world_from_sequence": np.eye(4).tolist(),
    }
    payload = build_trajectory_payload(
        meta, np.asarray([[0.0, 0.0, 0.0]]), None, np.asarray([0.0]))
    assert payload["quaternions"] is None
    assert np.isfinite(payload["view"]["yaw"])
    assert payload["view"]["span"] == pytest.approx(1e-3)
    assert np.allclose(payload["positions"][0], [0.0, 0.0, 0.0])


def test_trajectory_view_handles_zero_motion():
    view = trajectory_view(
        np.zeros((2, 3)), None,
        {"forward": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
         "right": [0.0, -1.0, 0.0]})
    assert np.isfinite(view["yaw"])
    assert view["span"] == pytest.approx(1e-3)


def test_trajectory_view_missing_quaternions_uses_displacement():
    view = trajectory_view(
        np.asarray([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]), None,
        {"forward": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
         "right": [0.0, -1.0, 0.0]})
    assert view["target"] == [0.0, 1.0, 0.0]
    assert view["yaw"] == pytest.approx(-np.pi / 2)
    assert view["pitch"] == 0.35
