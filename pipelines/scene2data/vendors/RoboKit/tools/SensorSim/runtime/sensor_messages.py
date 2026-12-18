"""ROS 1 message builders for SensorSim version 2 frames."""

import numpy as np

from sensor_msgs.msg import CameraInfo, Image


def _stamp(header):
    from rospy import Time

    return Time(int(header["stamp_sec"]), int(header["stamp_nsec"]))


def depth_message(header, depth):
    """Build a 32FC1 Image; depth is (height, width) float32, NaN preserved."""
    depth = np.ascontiguousarray(depth, dtype="<f4")
    if depth.ndim != 2:
        raise ValueError("depth must have shape (height, width)")
    height, width = depth.shape
    if int(header["height"]) != height or int(header["width"]) != width:
        raise ValueError("depth shape does not match header dimensions")

    message = Image()
    message.header.stamp = _stamp(header)
    message.header.frame_id = header["frame_id"]
    message.height = height
    message.width = width
    message.encoding = "32FC1"
    message.is_bigendian = 0
    message.step = width * 4
    message.data = depth.tobytes()
    return message


def camera_info_message(header):
    """Build CameraInfo with the actual K, no distortion, R=I and P=[K|0]."""
    message = CameraInfo()
    message.header.stamp = _stamp(header)
    message.header.frame_id = header["frame_id"]
    message.height = int(header["height"])
    message.width = int(header["width"])
    message.distortion_model = "plumb_bob"
    message.D = []
    fx = float(header["fx"])
    fy = float(header["fy"])
    cx = float(header["cx"])
    cy = float(header["cy"])
    message.K = [fx, 0.0, cx,
                 0.0, fy, cy,
                 0.0, 0.0, 1.0]
    message.R = [1.0, 0.0, 0.0,
                 0.0, 1.0, 0.0,
                 0.0, 0.0, 1.0]
    message.P = [fx, 0.0, cx, 0.0,
                 0.0, fy, cy, 0.0,
                 0.0, 0.0, 1.0, 0.0]
    return message
