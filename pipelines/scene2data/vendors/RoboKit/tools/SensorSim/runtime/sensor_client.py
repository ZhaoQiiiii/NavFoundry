"""ROS-free asynchronous SensorSim client (version 2 protocol).

The client is a thin socket wrapper: it does not import rospy and does not
spawn background threads. ``send_pose`` returns the sequence number carried by
the next pose; received frames expose the server's ``pose_seq`` metadata. This
is a streaming API, not a per-pose synchronous step.
"""

import socket
from typing import Optional, Tuple

import numpy as np

from sensor_protocol import (
    decode_cloud,
    decode_depth,
    encode_pose_header,
    receive_message,
)
from tcp_protocol import encode_message

CONNECT_TIMEOUT_SECONDS = 5.0
MINIMUM_RECEIVE_TIMEOUT_SECONDS = 2.5
RECEIVE_TIMEOUT_PERIODS = 3.0


def receive_timeout_seconds(lidar_rate_hz=None, depth_rate_hz=None):
    """Receive timeout that tolerates at least three configured frame periods.

    Slow software rendering can exceed the nominal rate; a 0.5 s timeout would
    close and reconnect the sockets instead of waiting for the next frame.
    """
    rates = [float(rate) for rate in (lidar_rate_hz, depth_rate_hz)
             if rate is not None and float(rate) > 0.0]
    if not rates:
        raise ValueError("至少需要一个正频率")
    return max(MINIMUM_RECEIVE_TIMEOUT_SECONDS,
               RECEIVE_TIMEOUT_PERIODS / min(rates))


class SensorClient:
    def __init__(self, host: str, pose_port: int,
                 cloud_port: Optional[int] = None,
                 depth_port: Optional[int] = None,
                 world_frame: str = "world",
                 body_frame: str = "base_link"):
        self.host = host
        self.pose_port = int(pose_port)
        self.cloud_port = int(cloud_port) if cloud_port is not None else None
        self.depth_port = int(depth_port) if depth_port is not None else None
        self.world_frame = world_frame
        self.body_frame = body_frame

        self.pose_seq = 0
        self._pose_socket = None
        self._cloud_socket = None
        self._depth_socket = None

    def _sockets(self):
        return (
            ("pose", "_pose_socket", self.pose_port),
            ("cloud", "_cloud_socket", self.cloud_port),
            ("depth", "_depth_socket", self.depth_port),
        )

    def _connect(self, port):
        return socket.create_connection((self.host, port),
                                        timeout=CONNECT_TIMEOUT_SECONDS)

    def _ensure_socket(self, name):
        attributes = {item[0]: (item[1], item[2]) for item in self._sockets()}
        attribute, port = attributes[name]
        sock = getattr(self, attribute)
        if sock is None:
            if port is None:
                raise ValueError("client 未配置 %s 端口" % name)
            sock = self._connect(port)
            setattr(self, attribute, sock)
        return sock

    def _close_socket(self, name):
        attributes = {item[0]: item[1] for item in self._sockets()}
        attribute = attributes[name]
        sock = getattr(self, attribute)
        setattr(self, attribute, None)
        if sock is None:
            return
        try:
            sock.close()
        except OSError:
            pass

    def close(self):
        for name, _, _ in self._sockets():
            self._close_socket(name)

    def send_pose(self, position, orientation_xyzw, stamp_sec,
                  stamp_nsec) -> int:
        self.pose_seq += 1
        header = encode_pose_header(
            seq=self.pose_seq, position=list(position),
            orientation_xyzw=list(orientation_xyzw),
            stamp_sec=int(stamp_sec), stamp_nsec=int(stamp_nsec),
            world_frame=self.world_frame, body_frame=self.body_frame)
        data = encode_message(header)
        last_error = None
        for _ in range(2):
            try:
                sock = self._ensure_socket("pose")
                sock.sendall(data)
                return self.pose_seq
            except OSError as error:
                last_error = error
                self._close_socket("pose")
        raise ConnectionError("发送 pose 失败: %s" % last_error)

    def _receive(self, name, decoder, timeout_s: float):
        last_error = None
        for attempt in range(2):
            try:
                sock = self._ensure_socket(name)
                sock.settimeout(float(timeout_s))
                header, payload = receive_message(
                    sock, self.world_frame, self.body_frame)
                return header, decoder(header, payload)
            except TimeoutError:
                # Drop a possibly half-read message so the next call starts clean.
                # The pose socket may silently point at a restarted server; force
                # a fresh connection on the next send.
                self._close_socket(name)
                self._close_socket("pose")
                raise
            except (OSError, EOFError, ValueError) as error:
                last_error = error
                self._close_socket(name)
                self._close_socket("pose")
                if attempt == 1:
                    raise
        raise ConnectionError("接收 %s 失败: %s" % (name, last_error))

    def receive_depth(self, timeout_s: float) -> Tuple[dict, np.ndarray]:
        return self._receive("depth", decode_depth, timeout_s)

    def receive_cloud(self, timeout_s: float) -> Tuple[dict, np.ndarray]:
        return self._receive("cloud", decode_cloud, timeout_s)
