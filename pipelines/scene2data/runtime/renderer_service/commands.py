"""Build the renderer commands used by a session."""

import os
from typing import Dict, List, Sequence

try:  # package import (tests, normal Python)
    from .protocol import ProtocolError, SessionConfig, SessionRequest
except ImportError:  # service.py executed directly from /opt/zerofoundry
    from protocol import ProtocolError, SessionConfig, SessionRequest  # type: ignore[no-redef]


def scene_asset(scene_dir: str, name: str) -> str:
    return os.path.join(scene_dir, "output", name)


def lidar_config_path(config: SessionConfig) -> str:
    candidates: Sequence[str] = config.lidar_config_candidates
    for candidate in candidates:
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    raise ProtocolError(
        "lidar_config_missing",
        "no LiDAR renderer config found in: %s"
        % ", ".join(candidates) if candidates else "no LiDAR config candidates",
    )


def build_gsplat_command(
    config: SessionConfig,
    scene_dir: str,
    pose_port: int,
    frame_port: int,
) -> List[str]:
    return [
        config.gsplat_python,
        "-u",
        config.gsplat_script,
        "--ply_file", scene_asset(scene_dir, "3dgs.ply"),
        "--params_file", config.gsplat_params,
        "--host", "0.0.0.0",
        "--pose-port", str(pose_port),
        "--frame-port", str(frame_port),
        "--enable_gimbal",
    ]


def build_lidar_command(
    config: SessionConfig,
    scene_dir: str,
    pose_port: int,
    cloud_port: int,
    cuda_device: int = 0,
) -> List[str]:
    return [
        config.lidar_binary,
        "--pcd_file", scene_asset(scene_dir, "mesh_surface.pcd"),
        "--config_file", lidar_config_path(config),
        "--host", "0.0.0.0",
        "--pose_port", str(pose_port),
        "--cloud_port", str(cloud_port),
        "--frame_id", "world",
        "--backend", "auto",
        "--cuda-device", str(cuda_device),
    ]


def build_commands(
    request: SessionRequest,
    ports: Dict[str, Dict[str, int]],
    config: SessionConfig,
) -> List[List[str]]:
    try:
        gsplat_ports = ports["gsplat"]
        gsplat_command = build_gsplat_command(
            config,
            request.scene_dir,
            int(gsplat_ports["pose"]),
            int(gsplat_ports["frame"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ProtocolError(
            "invalid_ports", "invalid gsplat port assignment: %s" % error)

    commands = [gsplat_command]
    if request.lidar:
        try:
            lidar_ports = ports["lidar"]
            commands.append(build_lidar_command(
                config,
                request.scene_dir,
                int(lidar_ports["pose"]),
                int(lidar_ports["cloud"]),
                cuda_device=config.cuda_device,
            ))
        except (KeyError, TypeError, ValueError) as error:
            raise ProtocolError(
                "invalid_ports", "invalid lidar port assignment: %s" % error)
    return commands
