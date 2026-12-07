import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "tools" / "data_manager" / "index_generator.py"


class IndexGeneratorTests(unittest.TestCase):
    def test_emits_group_to_target_without_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene_a"
            plans = scene / "scene_plans"
            plans.mkdir(parents=True)
            (plans / "all_tasks.txt").write_text(
                "Group 1\n0 0 0 0 0 0\n"
                "1 0 0 0 0 0 0\n2 0 0 0 0 0 0\n"
                "3 0 0 0 0 0 0\n4 0 0 0 0 0 0\n5 0 0 0 0 0 0\n",
                encoding="utf-8")
            (plans / "prompts.txt").write_text(
                "Group 1\nMove 1\nMove 2\nMove 3\nMove 4\nMove 5\n",
                encoding="utf-8")
            for index in range(1, 6):
                target = scene / "1" / str(index)
                (target / "images").mkdir(parents=True)
                (target / "images" / "a.jpg").write_text("x")
                (target / "target_points.csv").write_text(
                    "1,0.000,1.0,0.0,0.0,0.0,0.0,0.0,1.0\n")
            result = subprocess.run([
                sys.executable, str(INDEX), "--scene_dir", str(scene),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads((scene / "training_index.json").read_text())
            self.assertIn("Group 1", data)
            self.assertNotIn("Execution 1", data["Group 1"])
            self.assertIn("Start", data["Group 1"])
            self.assertEqual(
                sorted(k for k in data["Group 1"] if k.startswith("Target")),
                ["Target 1", "Target 2", "Target 3", "Target 4", "Target 5"])
            self.assertNotIn("/point/", data["Group 1"]["Target 1"]["ImagePath"])


if __name__ == "__main__":
    unittest.main()
