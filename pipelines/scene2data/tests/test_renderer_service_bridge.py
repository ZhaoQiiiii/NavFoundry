import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
BRIDGE = REPO_ROOT / "pipelines/scene2data/runtime/utils/renderer_bridge.sh"


class RendererBridgeTests(unittest.TestCase):
    def test_bridge_uses_vendor_bridge_scripts(self):
        text = BRIDGE.read_text(encoding="utf-8")
        self.assertIn(
            "GsplatRender/runtime/gsplat_ros_bridge.py", text)
        self.assertIn(
            "SensorSim/runtime/lidar_ros_bridge.py", text)
        self.assertIn(
            'PYTHONPATH="$ROBOKIT_VENDOR/tools/GsplatRender/runtime"', text)
        self.assertIn("--pose-port", text)
        self.assertIn("--cloud-port", text)
        self.assertIn("--pcd-file", text)
        self.assertIn("output/mesh_surface.pcd", text)

    def test_bridge_writes_exit_status(self):
        text = BRIDGE.read_text(encoding="utf-8")
        self.assertIn("bridge.exit", text)
        self.assertIn("trap", text)

    def test_help_and_missing_arguments(self):
        help_result = subprocess.run(
            ["bash", str(BRIDGE), "--help"], capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("renderer_bridge.sh", help_result.stdout)
        missing = subprocess.run(
            ["bash", str(BRIDGE)], capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2, missing.stderr)
