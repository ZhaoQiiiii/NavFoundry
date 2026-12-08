import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_manager"))

from scene_tracker import count_task_groups  # noqa: E402


class SceneTrackerTests(unittest.TestCase):
    def test_counts_numeric_group_dirs_directly_under_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            (scene / "1").mkdir(parents=True)
            (scene / "2").mkdir()
            (scene / "progress").mkdir()
            (scene / "scene_plans").mkdir()
            self.assertEqual(count_task_groups(scene), 2)

    def test_counts_groups_per_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            role = Path(tmp) / "InteriorGS" / "scene_a"
            (role / "1").mkdir(parents=True)
            (role / "2").mkdir()
            (role / "notes").mkdir()
            self.assertEqual(count_task_groups(role), 2)


if __name__ == "__main__":
    unittest.main()
