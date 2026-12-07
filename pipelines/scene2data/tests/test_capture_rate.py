import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from stamp_gate import FrameStampGate  # noqa: E402

DATA_SAVER = ROOT / "tools" / "data_collection" / "data_saver.py"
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
        self.assertIn("ZW_CAPTURE_FPS", text)
        self.assertNotIn("self.capture_fps = 15", text)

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
