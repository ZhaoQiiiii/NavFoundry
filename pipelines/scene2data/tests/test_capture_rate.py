import math
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from stamp_gate import FrameStampGate  # noqa: E402

DATA_SAVER = ROOT / "tools" / "data_collection" / "data_saver.py"
GSPLAT_PARAMS = ROOT / "configs" / "gsplat_params.yaml"
GSPLAT_PARAMS_FLOWPILOT = ROOT / "configs" / "gsplat_params_flowpilot.yaml"
RUN_SUPER = ROOT / "runtime" / "utils" / "run_super.sh"
RENDERER_SERVICE = ROOT / "runtime" / "utils" / "renderer_service.sh"


class CaptureRateTests(unittest.TestCase):
    def test_data_saver_uses_ros_time_to_nsec(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        self.assertIn("to_nsec()", text)
        self.assertNotIn("to_ns()", text)

    def test_data_saver_sync_queue_covers_100hz_odom(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        self.assertIn("queue_size=100", text)

    def test_data_saver_uses_capture_fps_env(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        self.assertIn("CAPTURE_FPS", text)
        self.assertNotIn("self.capture_fps = 15", text)

    def test_data_saver_passes_capture_fps_to_sample_buffer(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        self.assertIn("fps=self.capture_fps", text)

    def test_data_saver_uses_depth_size_env(self):
        text = DATA_SAVER.read_text(encoding="utf-8")
        self.assertIn("DEPTH_WIDTH", text)
        self.assertIn("DEPTH_HEIGHT", text)

    def test_default_gsplat_camera_keeps_640x480(self):
        render = yaml.safe_load(GSPLAT_PARAMS.read_text(encoding="utf-8"))["render"]
        self.assertEqual(render["width"], 640)
        self.assertEqual(render["height"], 480)
        self.assertAlmostEqual(render["fx"], 618.6)
        self.assertAlmostEqual(render["fy"], 618.6)
        self.assertAlmostEqual(render["cx"], 320.0)
        self.assertAlmostEqual(render["cy"], 240.0)

    def test_flowpilot_gsplat_camera_matches_source(self):
        render = yaml.safe_load(
            GSPLAT_PARAMS_FLOWPILOT.read_text(encoding="utf-8"))["render"]
        self.assertEqual(render["width"], 160)
        self.assertEqual(render["height"], 96)
        self.assertAlmostEqual(render["fx"], 80.0)
        self.assertAlmostEqual(render["fy"], 80.0)
        self.assertAlmostEqual(render["cx"], 79.5)
        self.assertAlmostEqual(render["cy"], 47.5)
        horizontal_fov = 2.0 * math.degrees(
            math.atan((render["width"] / 2.0) / render["fx"]))
        self.assertAlmostEqual(horizontal_fov, 90.0, places=4)

    def test_run_super_sets_sensing_rate(self):
        text = RUN_SUPER.read_text(encoding="utf-8")
        self.assertIn("sensing_rate", text)
        self.assertIn("CAPTURE_FPS", text)

    def test_renderer_service_mounts_gsplat_params(self):
        text = RENDERER_SERVICE.read_text(encoding="utf-8")
        self.assertIn("gsplat_params.yaml", text)
        self.assertIn("/opt/gsplat-render/config/params.yaml", text)

    def test_30hz_nanosecond_stamps_are_all_accepted(self):
        gate = FrameStampGate()
        stamps = [round(index * 1_000_000_000 / 30) for index in range(301)]
        self.assertEqual([stamp for stamp in stamps if gate.accept(stamp)], stamps)

    def test_duplicate_stamp_is_rejected(self):
        gate = FrameStampGate()
        self.assertTrue(gate.accept(1))
        self.assertFalse(gate.accept(1))


if __name__ == "__main__":
    unittest.main()
