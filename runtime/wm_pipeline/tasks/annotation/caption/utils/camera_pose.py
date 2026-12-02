"""Camera pose math for the locomotion captioner (ported from CameraCtrl).

Parses control-file pose lines, computes relative camera-to-world poses, and
summarizes first-vs-last motion into an English hint that is injected into the
VLM prompt. Motion thresholds are parameters (translation in metres, rotation
in degrees) rather than hardcoded constants.
"""

import cv2
import numpy as np

from pathlib import Path
from typing import Tuple


class Camera(object):
    """Copied from https://github.com/hehao13/CameraCtrl/blob/main/inference.py"""

    def __init__(self, entry):
        fx, fy, cx, cy = entry[1:5]
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        w2c_mat = np.array(entry[7:]).reshape(3, 4)
        w2c_mat_4x4 = np.eye(4)
        w2c_mat_4x4[:3, :] = w2c_mat
        self.w2c_mat = w2c_mat_4x4
        self.c2w_mat = np.linalg.inv(w2c_mat_4x4)


def get_relative_pose(cam_params):
    """Copied from https://github.com/hehao13/CameraCtrl/blob/main/inference.py"""
    abs_w2cs = [cam_param.w2c_mat for cam_param in cam_params]
    abs_c2ws = [cam_param.c2w_mat for cam_param in cam_params]
    cam_to_origin = 0
    target_cam_c2w = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, -cam_to_origin],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    abs2rel = target_cam_c2w @ abs_w2cs[0]
    ret_poses = [target_cam_c2w, ] + [abs2rel @ abs_c2w for abs_c2w in abs_c2ws[1:]]
    ret_poses = np.array(ret_poses, dtype=np.float32)
    return ret_poses


def camera_lines_to_pose_array(camera_lines):
    """(N,19) rows: frame, fx,fy,cx,cy,k1,k2, then 3x4 w2c flattened."""
    rows = []
    for line in camera_lines:
        vals = [float(x) for x in line.strip().split()]
        if len(vals) != 19:
            raise ValueError(f"Expect 19 values per line, got {len(vals)}")
        rows.append(vals)
    return np.asarray(rows, dtype=np.float64)


def rotation_matrix_to_euler_angles(R):
    """Rotation matrix -> Euler (roll, pitch, yaw); order roll(X) -> yaw(Z) -> pitch(Y)."""
    R = np.asarray(R, dtype=np.float64)
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(-R[2, 0], sy)
        pitch = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        yaw = np.arctan2(-R[2, 0], sy)
        pitch = 0.0

    return roll, pitch, yaw


def _shortest_angle_delta_deg(deg0, deg1):
    """Shortest signed delta deg1 - deg0 in [-180, 180), handles wrap."""
    return (float(deg1) - float(deg0) + 180.0) % 360.0 - 180.0


def motion_description_from_relative_c2ws(
    c2ws,
    is_angle_degree=True,
    trans_threshold_m: float = 0.1,
    rot_threshold_deg: float = 5.0,
):
    """First vs last c2w: translation + rotation deltas -> English motion text.

    Args:
        c2ws: (N,4,4) relative camera-to-world poses.
        is_angle_degree: report angles in degrees.
        trans_threshold_m: minimum translation delta (metres) to mention.
        rot_threshold_deg: minimum rotation delta (degrees) to mention.
    """
    relative_poses = np.asarray(c2ws, dtype=np.float64)
    if relative_poses.shape[0] == 0:
        return "No significant motion in this clip."
    first_6dof = None
    last_6dof = None
    for i, pose in enumerate(relative_poses):
        R = pose[:3, :3]
        t = pose[:3, 3]
        roll, pitch, yaw = rotation_matrix_to_euler_angles(R)
        if is_angle_degree:
            roll = np.degrees(roll)
            pitch = np.degrees(pitch)
            yaw = np.degrees(yaw)
        if i == 0:
            first_6dof = [t[0], t[1], t[2], roll, pitch, yaw]
        last_6dof = [t[0], t[1], t[2], roll, pitch, yaw]

    dx = last_6dof[0] - first_6dof[0]
    dy = last_6dof[1] - first_6dof[1]
    dz = last_6dof[2] - first_6dof[2]
    droll = _shortest_angle_delta_deg(first_6dof[3], last_6dof[3])
    dpitch = _shortest_angle_delta_deg(first_6dof[4], last_6dof[4])
    dyaw = _shortest_angle_delta_deg(first_6dof[5], last_6dof[5])

    result = []
    if abs(dx) > trans_threshold_m:
        result.append(f"{'move right' if dx > 0 else 'move left'} {abs(dx):.2f} m")
    if abs(dy) > trans_threshold_m:
        result.append(f"{'move down' if dy > 0 else 'move up'} {abs(dy):.2f} m")
    if abs(dz) > trans_threshold_m:
        result.append(f"{'move forward' if dz > 0 else 'move backward'} {abs(dz):.2f} m")
    if abs(dyaw) > rot_threshold_deg:
        result.append(f"{'turn right' if dyaw > 0 else 'turn left'} {abs(dyaw):.1f}°")
    if abs(dpitch) > rot_threshold_deg:
        result.append(f"{'tilt down' if dpitch > 0 else 'tilt up'} {abs(dpitch):.1f}°")
    if abs(droll) > rot_threshold_deg:
        result.append(f"{'roll clockwise' if droll > 0 else 'roll counter-clockwise'} {abs(droll):.1f}°")

    if result:
        return f"This clip: {', '.join(result)}"
    return "No significant motion in this clip."


def relative_c2ws_cameractrl(
    pose_rows,
    width=672,
    height=384,
    original_pose_width=832,
    original_pose_height=480,
):
    """Build Camera list, scale fx/fy for the sample aspect, then relative c2w (N,4,4)."""
    cam_params = [Camera(row) for row in pose_rows]

    sample_wh_ratio = width / height
    pose_wh_ratio = original_pose_width / original_pose_height
    if pose_wh_ratio > sample_wh_ratio:
        resized_ori_w = height * pose_wh_ratio
        for cam_param in cam_params:
            cam_param.fx = resized_ori_w * cam_param.fx / width
    else:
        resized_ori_h = width / pose_wh_ratio
        for cam_param in cam_params:
            cam_param.fy = resized_ori_h * cam_param.fy / height

    c2ws = get_relative_pose(cam_params)
    return np.asarray(c2ws, dtype=np.float64)


def video_frame_size(video_path: Path) -> Tuple[int, int]:
    """Return (width, height) from container metadata (0 when unavailable)."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    return w, h
