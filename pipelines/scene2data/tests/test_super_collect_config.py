import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GENERATOR = (REPO_ROOT / "pipelines/scene2data/vendor/SUPER/src/"
             "super_planner/config/gen_collect_config.py")


class GenCollectConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_generator(self, *args):
        output = self.root / "collect.yaml"
        return subprocess.run(
            [sys.executable, str(GENERATOR),
             "--out", str(output),
             "--pcd", "/tmp/scene.pcd",
             "--init-x", "1.0",
             "--init-y", "2.0",
             "--init-z", "1.5",
             "--init-yaw", "0.5",
             *args],
            capture_output=True, text=True,
        ), output

    def test_max_vel_is_injected(self):
        result, output = self.run_generator("--max-vel", "2.0")
        self.assertEqual(result.returncode, 0, result.stderr)
        text = output.read_text(encoding="utf-8")
        self.assertIn("max_vel: 2.0", text)
        self.assertNotIn("{{MAX_VEL}}", text)

    def test_max_vel_defaults_to_document_lower_bound(self):
        result, output = self.run_generator()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("max_vel: 3.0",
                      output.read_text(encoding="utf-8"))

    def test_invalid_max_vel_rejected(self):
        for value in ("0", "-1", "nan"):
            with self.subTest(value=value):
                result, _ = self.run_generator("--max-vel", value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--max-vel", result.stderr)


if __name__ == "__main__":
    unittest.main()
