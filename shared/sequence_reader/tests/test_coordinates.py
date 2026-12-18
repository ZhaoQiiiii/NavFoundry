import numpy as np
import pytest
from shared.sequence_reader.coordinates import (
    BODY_SUBJECT_AXES, CAMERA_SUBJECT_AXES, ESTIMATED_GRAVITY_AXES,
    SIMULATOR_WORLD_AXES, mean_camera_up, rotation_to_z_up,
    subject_basis, trajectory_to_world,
)


def test_subject_basis_camera_body_and_legacy_defaults():
    assert subject_basis("camera", CAMERA_SUBJECT_AXES) == {
        "forward": [0.0, 0.0, 1.0], "up": [0.0, -1.0, 0.0],
        "right": [1.0, 0.0, 0.0]}
    assert subject_basis("body", BODY_SUBJECT_AXES) == {
        "forward": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
        "right": [0.0, -1.0, 0.0]}
    assert subject_basis("body", "unspecified")["forward"] == [1.0, 0.0, 0.0]
    assert subject_basis("camera", "unspecified")["forward"] == [0.0, 0.0, 1.0]


def test_rotation_to_z_up_maps_tilted_up_to_z():
    up = np.asarray([0.3, -0.8, 0.5], dtype=float)
    up /= np.linalg.norm(up)
    rotation = rotation_to_z_up(up)
    assert np.allclose(rotation @ up, [0.0, 0.0, 1.0], atol=1e-9)
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert np.allclose(rotation_to_z_up([0, 0, 1]), np.eye(3))
    assert np.allclose(rotation_to_z_up([0, 0, -1]) @ [0, 0, -1],
                       [0, 0, 1], atol=1e-9)


def test_mean_camera_up_and_degenerate_opposite_cameras():
    assert np.allclose(mean_camera_up([[1, 0, 0, 0]]), [0, -1, 0])
    opposite = [[1, 0, 0, 0], [0, 0, 0, 1]]
    with pytest.raises(ValueError, match="camera_up_undefined"):
        mean_camera_up(opposite)


def test_trajectory_to_world_applies_scene_transform_and_legacy_camera_up():
    yaw90 = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3],
                      [0, 0, 0, 1]], dtype=float)
    body = {"pose_subject": "body", "subject_axes": BODY_SUBJECT_AXES,
            "reference_axes": SIMULATOR_WORLD_AXES,
            "world_from_sequence": yaw90.tolist()}
    p, q = trajectory_to_world(body, np.array([[1.0, 0.0, 0.0]]),
                               np.array([[1.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(p, [[1.0, 3.0, 3.0]])
    legacy_camera = {"pose_subject": "camera",
                     "subject_axes": CAMERA_SUBJECT_AXES,
                     "reference_axes": "unspecified",
                     "world_from_sequence": np.eye(4).tolist()}
    p, q = trajectory_to_world(legacy_camera, np.array([[0.0, 0.0, 1.0]]),
                               np.array([[1.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(p, [[0.0, 1.0, 0.0]], atol=1e-9)
    up_world = np.eye(4)
    up_world[:3, :3] = rotation_to_z_up([0, -1, 0])
    explicit = dict(legacy_camera, reference_axes=ESTIMATED_GRAVITY_AXES,
                    world_from_sequence=up_world.tolist())
    p2, _ = trajectory_to_world(explicit, np.array([[0.0, 0.0, 1.0]]),
                                np.array([[1.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(p2, p, atol=1e-9)
    legacy_body = {"pose_subject": "body", "subject_axes": "unspecified",
                   "reference_axes": "unspecified",
                   "world_from_sequence": yaw90.tolist()}
    p3, _ = trajectory_to_world(legacy_body, np.array([[1.0, 0.0, 0.0]]),
                                np.array([[1.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(p3, [[1.0, 3.0, 3.0]])
