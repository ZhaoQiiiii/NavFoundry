"""SensorSim version 2 wire protocol.

The framing is identical to the legacy ``LDSM`` version 1 protocol; only the
JSON header semantics differ. Depth payloads are little-endian float32
row-major optical-axis Z values in metres; NaN marks an invalid pixel.
"""

import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tcp_protocol import (
    MAGIC,
    MAX_HEADER_BYTES,
    MAX_PAYLOAD_BYTES,
    MESSAGE_DEADLINE_SECONDS,
    MESSAGE_PREFIX,
    encode_message,
    recv_exact,
)

PROTOCOL_VERSION = 2
DEPTH_SENSOR_ID = "depth_camera"
LIDAR_SENSOR_ID = "lidar"
DEPTH_ENCODING = "32FC1"
DEPTH_KIND = "z"
DEPTH_UNIT = "m"
POINT_BYTES = 16
FLOAT_BYTES = 4

Message = Tuple[Dict[str, Any], bytes]


def is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def require_integer(header: Dict[str, Any], key: str) -> int:
    value = header.get(key)
    if not is_integer(value):
        raise ValueError("%s 必须是整数: %r" % (key, value))
    return value


def require_number(header: Dict[str, Any], key: str) -> float:
    value = header.get(key)
    if not is_finite_number(value):
        raise ValueError("%s 必须是有限数值: %r" % (key, value))
    return float(value)


def require_string(header: Dict[str, Any], key: str) -> str:
    value = header.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError("%s 必须是非空字符串: %r" % (key, value))
    return value


def require_finite_vector(header: Dict[str, Any], key: str,
                          length: int) -> List[float]:
    value = header.get(key)
    if not isinstance(value, list) or len(value) != length:
        raise ValueError("%s 必须是长度为 %d 的数组: %r" % (key, length, value))
    for item in value:
        if not is_finite_number(item):
            raise ValueError("%s 必须是有限数值: %r" % (key, value))
    return [float(item) for item in value]


def validate_stamp(header: Dict[str, Any]) -> None:
    if require_integer(header, "stamp_sec") < 0:
        raise ValueError("stamp_sec 不能为负")
    stamp_nsec = require_integer(header, "stamp_nsec")
    if not 0 <= stamp_nsec < 1000000000:
        raise ValueError("stamp_nsec 超出范围: %r" % (stamp_nsec,))


def _validate_version(header: Dict[str, Any]) -> None:
    if header.get("version") != PROTOCOL_VERSION:
        raise ValueError("不支持的消息版本: %r" % (header.get("version"),))


def encode_pose_header(seq: int, position: List[float],
                       orientation_xyzw: List[float], stamp_sec: int,
                       stamp_nsec: int, world_frame: str,
                       body_frame: str) -> Dict[str, Any]:
    """Build a version 2 pose header (xyzw quaternion)."""
    if not is_integer(seq) or seq < 0:
        raise ValueError("seq 必须是非负整数")
    if not is_integer(stamp_sec) or not is_integer(stamp_nsec):
        raise ValueError("stamp 必须是整数")
    if len(position) != 3 or not all(is_finite_number(v) for v in position):
        raise ValueError("position 必须是 3 个有限数值")
    if len(orientation_xyzw) != 4 or not all(
            is_finite_number(v) for v in orientation_xyzw):
        raise ValueError("orientation 必须是 4 个有限数值")
    if all(float(v) == 0.0 for v in orientation_xyzw):
        raise ValueError("orientation 四元数不能为零")
    if not world_frame or not body_frame:
        raise ValueError("world_frame/body_frame 必须是非空字符串")
    return {
        "version": PROTOCOL_VERSION,
        "type": "pose",
        "seq": int(seq),
        "stamp_sec": int(stamp_sec),
        "stamp_nsec": int(stamp_nsec),
        "position": [float(v) for v in position],
        "orientation": [float(v) for v in orientation_xyzw],
        "world_frame": world_frame,
        "body_frame": body_frame,
    }


def validate_pose_header(header: Dict[str, Any], payload_length: int,
                         world_frame: Optional[str] = None,
                         body_frame: Optional[str] = None) -> None:
    if payload_length != 0:
        raise ValueError("pose 消息不应携带载荷")
    _validate_version(header)
    if header.get("type") != "pose":
        raise ValueError("期望 pose 消息: %r" % (header.get("type"),))
    if require_integer(header, "seq") < 0:
        raise ValueError("seq 不能为负")
    validate_stamp(header)
    require_finite_vector(header, "position", 3)
    orientation = require_finite_vector(header, "orientation", 4)
    if all(component == 0.0 for component in orientation):
        raise ValueError("orientation 四元数不能为零")
    header_world = require_string(header, "world_frame")
    header_body = require_string(header, "body_frame")
    if world_frame is not None and header_world != world_frame:
        raise ValueError("world_frame 不匹配: %r != %r" % (
            header_world, world_frame))
    if body_frame is not None and header_body != body_frame:
        raise ValueError("body_frame 不匹配: %r != %r" % (
            header_body, body_frame))


def validate_depth_header(header: Dict[str, Any], payload_length: int) -> None:
    _validate_version(header)
    if header.get("type") != "depth":
        raise ValueError("期望 depth 消息: %r" % (header.get("type"),))
    if require_string(header, "sensor_id") != DEPTH_SENSOR_ID:
        raise ValueError("unexpected depth sensor_id: %r" % (
            header.get("sensor_id"),))
    if require_integer(header, "frame_seq") < 0:
        raise ValueError("frame_seq 不能为负")
    if require_integer(header, "pose_seq") < 0:
        raise ValueError("pose_seq 不能为负")
    validate_stamp(header)
    require_string(header, "frame_id")

    width = require_integer(header, "width")
    height = require_integer(header, "height")
    if width <= 0 or height <= 0:
        raise ValueError("width/height 必须为正: %d x %d" % (width, height))
    if width > MAX_PAYLOAD_BYTES // FLOAT_BYTES or \
            height > MAX_PAYLOAD_BYTES // FLOAT_BYTES:
        raise ValueError("图像尺寸超出载荷上限: %d x %d" % (width, height))

    if require_string(header, "encoding") != DEPTH_ENCODING:
        raise ValueError("encoding 必须是 %s" % DEPTH_ENCODING)
    if require_string(header, "depth_kind") != DEPTH_KIND:
        raise ValueError("depth_kind 必须是 %s" % DEPTH_KIND)
    if require_string(header, "unit") != DEPTH_UNIT:
        raise ValueError("unit 必须是 %s" % DEPTH_UNIT)

    fx = require_number(header, "fx")
    fy = require_number(header, "fy")
    require_number(header, "cx")
    require_number(header, "cy")
    near_m = require_number(header, "near_m")
    far_m = require_number(header, "far_m")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("fx/fy 必须大于 0")
    if near_m <= 0.0 or far_m <= near_m:
        raise ValueError("near_m/far_m 非法")

    step = require_integer(header, "step")
    payload_bytes = require_integer(header, "payload_bytes")
    if step != width * FLOAT_BYTES:
        raise ValueError("step 与 width*4 不符: %d != %d" % (
            step, width * FLOAT_BYTES))
    expected_bytes = step * height
    if payload_bytes != expected_bytes:
        raise ValueError("payload_bytes 与 step*height 不符: %d != %d" % (
            payload_bytes, expected_bytes))
    if payload_bytes > MAX_PAYLOAD_BYTES:
        raise ValueError("payload_bytes 超过载荷上限: %d" % payload_bytes)
    if payload_length != payload_bytes:
        raise ValueError("载荷长度与 payload_bytes 不符: %d != %d" % (
            payload_length, payload_bytes))


def decode_depth(header: Dict[str, Any], payload: bytes) -> np.ndarray:
    """Return a (height, width) float32 array; NaN marks invalid pixels."""
    validate_depth_header(header, len(payload))
    width = int(header["width"])
    height = int(header["height"])
    values = np.frombuffer(payload, dtype="<f4")
    if values.size != width * height:
        raise ValueError("payload 浮点数数量不符: %d != %d" % (
            values.size, width * height))
    return values.reshape(height, width).copy()


def validate_cloud_header(header: Dict[str, Any], payload_length: int) -> None:
    _validate_version(header)
    if header.get("type") != "cloud":
        raise ValueError("期望 cloud 消息: %r" % (header.get("type"),))
    if require_string(header, "sensor_id") != LIDAR_SENSOR_ID:
        raise ValueError("unexpected cloud sensor_id: %r" % (
            header.get("sensor_id"),))
    if require_integer(header, "frame_seq") < 0:
        raise ValueError("frame_seq 不能为负")
    if require_integer(header, "pose_seq") < 0:
        raise ValueError("pose_seq 不能为负")
    validate_stamp(header)
    require_string(header, "frame_id")
    point_count = require_integer(header, "point_count")
    point_bytes = require_integer(header, "point_bytes")
    if point_count < 0 or point_bytes < 0:
        raise ValueError("point_count/point_bytes 不能为负")
    if point_bytes != point_count * POINT_BYTES:
        raise ValueError("point_bytes 与 point_count 不符")
    if point_bytes > MAX_PAYLOAD_BYTES:
        raise ValueError("point_bytes 超过载荷上限")
    if payload_length != point_bytes:
        raise ValueError("载荷长度与 point_bytes 不符")


def decode_cloud(header: Dict[str, Any], payload: bytes) -> np.ndarray:
    """Return an (N, 4) float32 xyz/intensity array."""
    validate_cloud_header(header, len(payload))
    point_count = int(header["point_count"])
    values = np.frombuffer(payload, dtype="<f4")
    if values.size != point_count * 4:
        raise ValueError("payload 浮点数数量不符")
    return values.reshape(point_count, 4).copy()


def validate_header(header: Dict[str, Any], payload_length: int,
                    world_frame: Optional[str] = None,
                    body_frame: Optional[str] = None) -> None:
    message_type = header.get("type")
    if message_type == "pose":
        validate_pose_header(header, payload_length, world_frame, body_frame)
    elif message_type == "depth":
        validate_depth_header(header, payload_length)
    elif message_type == "cloud":
        validate_cloud_header(header, payload_length)
    else:
        raise ValueError("未知消息类型: %r" % (message_type,))


def receive_message(sock, world_frame: Optional[str] = None,
                    body_frame: Optional[str] = None) -> Message:
    """Receive one version 2 message. The socket timeout bounds idle waits."""
    prefix = recv_exact(sock, MESSAGE_PREFIX.size)
    magic, header_length, payload_length = MESSAGE_PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise ValueError("非法消息 magic: %r" % (magic,))
    if header_length > MAX_HEADER_BYTES:
        raise ValueError("消息头长度 %d 超过上限 %d" % (
            header_length, MAX_HEADER_BYTES))
    if payload_length > MAX_PAYLOAD_BYTES:
        raise ValueError("消息载荷长度 %d 超过上限 %d" % (
            payload_length, MAX_PAYLOAD_BYTES))

    deadline = time.monotonic() + MESSAGE_DEADLINE_SECONDS
    header_bytes = recv_exact(sock, header_length, deadline)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("消息头不是合法 JSON: %s" % error) from error
    if not isinstance(header, dict):
        raise ValueError("消息头必须是 JSON 对象")
    validate_header(header, payload_length, world_frame, body_frame)
    payload = recv_exact(sock, payload_length, deadline)
    return header, payload


def send_pose(sock, seq: int, position: List[float],
              orientation_xyzw: List[float], stamp_sec: int, stamp_nsec: int,
              world_frame: str, body_frame: str) -> None:
    header = encode_pose_header(seq, position, orientation_xyzw, stamp_sec,
                                stamp_nsec, world_frame, body_frame)
    sock.sendall(encode_message(header))
