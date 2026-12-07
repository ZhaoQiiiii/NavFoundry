import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME = REPO_ROOT / "pipelines/scene2data/runtime"
sys.path.insert(0, str(RUNTIME))

from renderer_service.commands import (  # noqa: E402
    build_commands,
    build_gsplat_command,
    build_lidar_command,
)
from renderer_service.protocol import (  # noqa: E402
    ProtocolError,
    SessionConfig,
    SessionRequest,
)


class RendererCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.datasets = self.root / "datasets"
        self.scene = self.datasets / "InteriorGS" / "scene_a"
        (self.scene / "output").mkdir(parents=True)
        (self.scene / "output" / "3dgs.ply").write_bytes(b"ply")
        (self.scene / "output" / "mesh_surface.pcd").write_bytes(b"pcd")
        self.lidar_config = self.root / "sensorsim.yaml"
        self.lidar_config.write_text("sensor: lidar\n", encoding="utf-8")
        self.config = SessionConfig(
            datasets_dir=str(self.datasets),
            log_dir=str(self.root / "logs"),
            lidar_config_candidates=(str(self.lidar_config),),
            cuda_device=1,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_gsplat_command_uses_fixed_image_paths(self):
        command = build_gsplat_command(
            self.config, str(self.scene), 19080, 19081)
        self.assertEqual(command[0], "/opt/gsplat-venv/bin/python")
        self.assertIn("/opt/gsplat-render/runtime/gsplat_render_tcp.py", command)
        self.assertIn("--host", command)
        self.assertIn("0.0.0.0", command)
        self.assertIn("--enable_gimbal", command)
        self.assertIn("--ply_file", command)
        self.assertIn(
            str(self.scene / "output" / "3dgs.ply"), command)
        self.assertIn("--pose-port", command)
        self.assertIn("19080", command)
        self.assertIn("--frame-port", command)
        self.assertIn("19081", command)

    def test_lidar_command_uses_existing_config(self):
        command = build_lidar_command(
            self.config, str(self.scene), 19082, 19083)
        self.assertIn("/opt/lidar-render/bin/lidar_render_tcp", command)
        self.assertIn(str(self.lidar_config), command)
        self.assertIn("--pcd_file", command)
        self.assertIn(
            str(self.scene / "output" / "mesh_surface.pcd"), command)
        self.assertIn("--pose_port", command)
        self.assertIn("--cloud_port", command)
        self.assertIn("--frame_id", command)
        self.assertIn("--backend", command)
        self.assertIn("--cuda-device", command)

    def test_lidar_command_fails_without_config(self):
        config = replace(
            self.config,
            lidar_config_candidates=(str(self.root / "missing.yaml"),),
        )
        with self.assertRaises(ProtocolError) as ctx:
            build_lidar_command(config, str(self.scene), 19082, 19083)
        self.assertEqual(ctx.exception.code, "lidar_config_missing")

    def test_build_commands_without_lidar_only_returns_gsplat(self):
        commands = build_commands(
            SessionRequest(str(self.scene), lidar=False),
            {"gsplat": {"pose": 19080, "frame": 19081}},
            self.config,
        )
        self.assertEqual(len(commands), 1)
        self.assertIn("gsplat_render_tcp.py", " ".join(commands[0]))

    def test_build_commands_with_lidar_returns_both(self):
        commands = build_commands(
            SessionRequest(str(self.scene), lidar=True),
            {
                "gsplat": {"pose": 19080, "frame": 19081},
                "lidar": {"pose": 19082, "cloud": 19083},
            },
            self.config,
        )
        self.assertEqual(len(commands), 2)
        self.assertIn("gsplat_render_tcp.py", " ".join(commands[0]))
        self.assertIn("lidar_render_tcp", " ".join(commands[1]))

    def test_build_commands_supports_per_session_cuda_device(self):
        command = build_lidar_command(
            self.config, str(self.scene), 19082, 19083, cuda_device=3)
        self.assertEqual(command[command.index("--cuda-device") + 1], "3")

    def test_lidar_command_defaults_cuda_device_to_zero(self):
        command = build_lidar_command(
            self.config, str(self.scene), 19082, 19083)
        self.assertEqual(command[command.index("--cuda-device") + 1], "0")

    def test_build_commands_uses_config_cuda_device(self):
        commands = build_commands(
            SessionRequest(str(self.scene), lidar=True),
            {
                "gsplat": {"pose": 19080, "frame": 19081},
                "lidar": {"pose": 19082, "cloud": 19083},
            },
            self.config,
        )
        self.assertEqual(
            commands[1][commands[1].index("--cuda-device") + 1], "1")
