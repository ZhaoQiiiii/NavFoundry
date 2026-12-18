"""World-coordinate conventions shared by sequence producers and renderers."""

import numpy as np

from .normalize import (
    quat_normalize,
    quat_multiply,
    quaternion_from_rotation,
    rotation_from_quaternion,
)

CAMERA_SUBJECT_AXES = "OpenCV_right_down_forward"
BODY_SUBJECT_AXES = "flu_x_forward_y_left_z_up"
SIMULATOR_WORLD_AXES = "simulator_world_z_up"
ESTIMATED_GRAVITY_AXES = "estimated_gravity_z_up"

SUBJECT_BASIS_BY_AXES = {
    CAMERA_SUBJECT_AXES: {
        "forward": [0.0, 0.0, 1.0],
        "up": [0.0, -1.0, 0.0],
        "right": [1.0, 0.0, 0.0],
    },
    BODY_SUBJECT_AXES: {
        "forward": [1.0, 0.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "right": [0.0, -1.0, 0.0],
    },
}


def subject_basis(pose_subject, subject_axes):
    """Return the local forward/up/right basis for the pose subject."""
    axes = subject_axes
    if axes in (None, "", "unspecified"):
        if pose_subject == "camera":
            axes = CAMERA_SUBJECT_AXES
        elif pose_subject == "body":
            axes = BODY_SUBJECT_AXES
        else:
            raise ValueError("unknown_pose_subject")
    basis = SUBJECT_BASIS_BY_AXES.get(axes)
    if basis is None:
        raise ValueError("unknown_subject_axes")
    return {key: list(value) for key, value in basis.items()}


def mean_camera_up(quaternions):
    """Return the unit mean camera up direction from wxyz world quaternions."""
    values = np.asarray(quaternions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4 or not len(values):
        raise ValueError("camera_up_undefined")
    camera_up = np.asarray([0.0, -1.0, 0.0], dtype=np.float64)
    directions = [
        rotation_from_quaternion(row) @ camera_up for row in values
    ]
    mean = np.mean(directions, axis=0)
    norm = float(np.linalg.norm(mean))
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("camera_up_undefined")
    return mean / norm


def rotation_to_z_up(up):
    """Return a proper rotation that maps ``up`` to the world +Z axis."""
    vector = np.asarray(up, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("up_vector_undefined")
    vector = vector / norm
    target = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    axis = np.cross(vector, target)
    sine = float(np.linalg.norm(axis))
    cosine = float(np.dot(vector, target))
    if sine < 1e-12:
        if cosine > 0.0:
            return np.eye(3, dtype=np.float64)
        return np.diag([1.0, -1.0, -1.0])
    angle = float(np.arctan2(sine, cosine))
    axis = axis / sine
    skew = np.asarray([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )


def trajectory_to_world(meta, positions, quaternions=None):
    """Map a sequence-local trajectory into its reference world frame."""
    meta = meta if isinstance(meta, dict) else {}
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("invalid_sequence_positions")
    raw_transform = meta.get("world_from_sequence")
    if raw_transform is None:
        transform = np.eye(4, dtype=np.float64)
    else:
        transform = np.asarray(raw_transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("invalid_world_from_sequence")
    rotation = transform[:3, :3]
    world_points = points @ rotation.T + transform[:3, 3]
    world_quaternions = None
    if quaternions is not None:
        values = np.asarray(quaternions, dtype=np.float64)
        if (values.ndim != 2 or values.shape != (len(points), 4)
                or not np.isfinite(values).all()):
            raise ValueError("invalid_sequence_quaternions")
        world_rotation = quaternion_from_rotation(rotation)
        world_quaternions = quat_normalize(
            quat_multiply(world_rotation[None, :], values))
    reference = meta.get("reference_axes")
    if (reference in (None, "", "unspecified")
            and meta.get("pose_subject") == "camera"
            and world_quaternions is not None):
        up_rotation = rotation_to_z_up(mean_camera_up(world_quaternions))
        world_points = world_points @ up_rotation.T
        up_quaternion = quaternion_from_rotation(up_rotation)
        world_quaternions = quat_normalize(
            quat_multiply(up_quaternion[None, :], world_quaternions))
    return world_points, world_quaternions
