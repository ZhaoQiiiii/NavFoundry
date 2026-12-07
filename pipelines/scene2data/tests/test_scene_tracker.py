import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_manager"))

from scene_tracker import count_task_groups, move_scenes  # noqa: E402


class SceneTrackerTests(unittest.TestCase):
    def test_counts_numeric_group_dirs_directly_under_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            (scene / "1").mkdir(parents=True)
            (scene / "2").mkdir()
            (scene / "progress").mkdir()
            (scene / "scene_plans").mkdir()
            self.assertEqual(count_task_groups(scene), 2)

    def test_move_moves_whole_scene_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "staging" / "InteriorGS"
            dest = root / "ready" / "InteriorGS"
            scene = source / "scene_a"
            (scene / "1" / "1").mkdir(parents=True)
            record = root / "finished.txt"
            args = SimpleNamespace(
                source=str(source), dest=str(dest), file=str(record),
                threshold=1, target_type="point", dataset_name="InteriorGS",
            )
            move_scenes(args)
            self.assertTrue((dest / "scene_a" / "1" / "1").is_dir())
            self.assertFalse((source / "scene_a").exists())


if __name__ == "__main__":
    unittest.main()
