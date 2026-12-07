"""Request, response, and configuration types for the renderer service."""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


class ProtocolError(Exception):
    """A request or session error that maps to an HTTP status code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class CapacityError(ProtocolError):
    """The service already has the maximum number of active sessions."""

    def __init__(self, message: str = "renderer service is at capacity") -> None:
        super().__init__("capacity_exceeded", message)


@dataclass
class SessionRequest:
    scene_dir: str
    lidar: bool
    client_id: str = ""

    @classmethod
    def from_json(cls, payload: Any) -> "SessionRequest":
        if not isinstance(payload, dict):
            raise ProtocolError(
                "invalid_request", "request body must be a JSON object")
        scene_dir = payload.get("scene_dir")
        if not isinstance(scene_dir, str) or not scene_dir:
            raise ProtocolError(
                "invalid_request", "scene_dir must be a non-empty string")
        if not os.path.isabs(scene_dir):
            raise ProtocolError(
                "invalid_scene_dir", "scene_dir must be an absolute path")
        lidar = payload.get("lidar")
        if not isinstance(lidar, bool):
            raise ProtocolError(
                "invalid_request", "lidar must be a boolean")
        client_id = payload.get("client_id", "")
        if not isinstance(client_id, str):
            raise ProtocolError(
                "invalid_request", "client_id must be a string")
        return cls(scene_dir=scene_dir, lidar=lidar, client_id=client_id)


@dataclass
class SessionInfo:
    session_id: str
    state: str
    ports: Dict[str, Dict[str, int]]
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "state": self.state,
            "ports": {
                name: dict(values) for name, values in self.ports.items()
            },
            "error": self.error,
        }


@dataclass
class SessionConfig:
    datasets_dir: str
    log_dir: str
    max_sessions: int = 2
    readiness_timeout: float = 120.0
    session_ttl: float = 300.0
    gsplat_python: str = "/opt/gsplat-venv/bin/python"
    gsplat_script: str = "/opt/gsplat-render/runtime/gsplat_render_tcp.py"
    gsplat_params: str = "/opt/gsplat-render/config/params.yaml"
    lidar_binary: str = "/opt/lidar-render/bin/lidar_render_tcp"
    lidar_config_candidates: Tuple[str, ...] = field(
        default=(
            "/opt/robokit/config/sensorsim.yaml",
            "/opt/lidar-render/config/params.yaml",
        )
    )
    cuda_device: int = 0
