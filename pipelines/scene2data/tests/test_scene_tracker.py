import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_manager"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from sample_layout import scene_sequence_name  # noqa: E402
from scene_tracker import count_task_groups  # noqa: E402


def write_record(sample_dir, group_id=None, target_index=None,
                 sequence_id=None):
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    record = {"schema": "zero-foundry/sample-v1", "status": "ok",
              "exit_code": 0}
    if group_id is not None:
        record["group_id"] = str(group_id)
    if target_index is not None:
        record["target_index"] = target_index
    if sequence_id is not None:
        record["sequence_id"] = sequence_id
    (sample_dir / "record.json").write_text(
        json.dumps(record), encoding="utf-8")
    return sample_dir


class SceneTrackerTests(unittest.TestCase):
    def test_counts_numeric_groups_from_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            write_record(scene / "1" / "1")
            write_record(scene / "2" / "1")
            (scene / "progress").mkdir()
            (scene / "scene_plans").mkdir()
            self.assertEqual(count_task_groups(scene), 2)

    def test_flat_sequences_count_as_logical_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            for group in ("1", "2"):
                for target in range(1, 6):
                    name = scene_sequence_name(group, target)
                    write_record(scene / name, group_id=group,
                                 target_index=target, sequence_id=name)
            self.assertEqual(count_task_groups(scene), 2)

    def test_counts_groups_per_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            role = Path(tmp) / "InteriorGS" / "scene_a"
            write_record(role / "1" / "1")
            write_record(role / "2" / "1")
            (role / "notes").mkdir()
            self.assertEqual(count_task_groups(role), 2)

    def test_empty_numeric_dirs_do_not_count_as_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            (scene / "1").mkdir(parents=True)
            (scene / "2").mkdir()
            self.assertEqual(count_task_groups(scene), 0)


if __name__ == "__main__":
    unittest.main()
