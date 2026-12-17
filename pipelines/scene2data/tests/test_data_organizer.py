import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORGANIZER = ROOT / "tools" / "data_manager" / "data_organizer.py"
for path in (ROOT / "tools" / "data_manager",
             ROOT / "tools" / "data_collection",
             ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from data_organizer import archive_samples  # noqa: E402
from sample_layout import list_scene_samples, scene_sequence_name  # noqa: E402
from test_sample_summary import write_trajectory_sample  # noqa: E402


def write_source_sample(directory, group_id="1", target_index=1,
                        sequence_id=None):
    directory = Path(directory)
    write_trajectory_sample(directory)
    record = {
        "schema": "zero-foundry/sequence", "status": "ok", "exit_code": 0,
        "frames": 3, "rgb_frames": 0, "depth_frames": 3,
        "record_color": False, "record_depth": True, "group_id": group_id,
        "target_index": target_index,
        "sequence_id": sequence_id or scene_sequence_name(
            group_id, target_index),
    }
    (directory / "record.json").write_text(json.dumps(record))
    return directory


class DataOrganizerTests(unittest.TestCase):
    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, str(ORGANIZER), *map(str, arguments)],
            capture_output=True, text=True)

    def test_flattens_samples_directly_under_target_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            target = root / "target"
            for index in range(1, 6):
                (source / str(index)).mkdir(parents=True)
                (source / str(index) / "data.csv").write_text("x\n")
            result = self.run_cli(
                "--source-dir", source, "--target-dir", target,
                "--target-name", "1", "--layout", "grouped")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(sorted(p.name for p in (target / "1").iterdir()),
                             ["1", "2", "3", "4", "5"])

    def test_start_index_continues_after_existing_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            target = root / "target"
            for index in range(1, 3):
                (source / str(index)).mkdir(parents=True)
                (source / str(index) / "data.csv").write_text("new\n")
            for index in range(1, 6):
                (target / "1" / str(index)).mkdir(parents=True)
            result = self.run_cli(
                "--source-dir", source, "--target-dir", target,
                "--target-name", "1", "--start-index", "6",
                "--layout", "grouped")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                sorted(p.name for p in (target / "1").iterdir()),
                ["1", "2", "3", "4", "5", "6", "7"])

    def test_existing_target_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            target = root / "target"
            (source / "1").mkdir(parents=True)
            (source / "1" / "data.csv").write_text("new\n")
            (target / "1" / "1").mkdir(parents=True)
            (target / "1" / "1" / "data.csv").write_text("old\n")
            result = self.run_cli(
                "--source-dir", source, "--target-dir", target,
                "--target-name", "1", "--layout", "grouped")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(
                (target / "1" / "1" / "data.csv").read_text(), "old\n")

    def test_flat_archive_writes_five_parallel_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "scene"
            for index in range(1, 6):
                write_source_sample(source / str(index), target_index=index)
            paths = archive_samples(source, target, group_id="1",
                                    layout="flat")
            self.assertEqual(len(paths), 5)
            self.assertEqual(
                sorted(path.name for path in target.iterdir()),
                [scene_sequence_name("1", index) for index in range(1, 6)])
            rows = list_scene_samples(target, published_only=True)
            self.assertEqual(len(rows), 5)
            self.assertEqual([row["target_index"] for row in rows],
                             [1, 2, 3, 4, 5])

    def test_grouped_archive_keeps_group_and_target_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "batch"
            for index in range(1, 4):
                (source / str(index)).mkdir(parents=True)
                (source / str(index) / "data.csv").write_text("x\n")
            paths = archive_samples(source, target, group_id="2",
                                    start_index=6, layout="grouped")
            self.assertEqual([path.name for path in paths], ["6", "7", "8"])
            self.assertTrue(all(path.parent.name == "2" for path in paths))

    def test_record_target_number_is_not_rewritten_by_enumeration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "scene"
            write_source_sample(source / "1", target_index=7)
            write_source_sample(source / "2", target_index=8)
            paths = archive_samples(source, target, group_id="1",
                                    layout="flat")
            self.assertEqual([path.name for path in paths], [
                scene_sequence_name("1", 7), scene_sequence_name("1", 8)])

    def test_second_copy_failure_keeps_first_published_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "scene"
            write_source_sample(source / "1", target_index=1)
            broken = source / "2"
            write_source_sample(broken, target_index=2)
            (broken / "depth.npy").unlink()
            with self.assertRaises(ValueError):
                archive_samples(source, target, group_id="1", layout="flat")
            self.assertTrue(
                (target / scene_sequence_name("1", 1) / "record.json").is_file())
            self.assertFalse(
                (target / scene_sequence_name("1", 2)).exists())
            self.assertEqual(list(target.glob(".staging-*")), [])
            rows = list_scene_samples(target, published_only=True)
            self.assertEqual([row["target_index"] for row in rows], [1])

    def test_staging_never_appears_as_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "scene"
            write_source_sample(source / "1", target_index=1)
            archive_samples(source, target, group_id="1", layout="flat")
            self.assertEqual(list(target.glob(".staging-*")), [])
            rows = list_scene_samples(target)
            self.assertEqual([row["layout"] for row in rows], ["flat"])
            self.assertTrue(rows[0]["published"])

    def test_existing_target_bytes_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "scene"
            write_source_sample(source / "1", target_index=1)
            existing = target / scene_sequence_name("1", 1)
            existing.mkdir(parents=True)
            (existing / "payload.bin").write_bytes(b"old-bytes")
            with self.assertRaises(ValueError):
                archive_samples(source, target, group_id="1", layout="flat")
            self.assertEqual(
                (existing / "payload.bin").read_bytes(), b"old-bytes")
            self.assertEqual(sorted(path.name for path in existing.iterdir()),
                             ["payload.bin"])

    def test_archive_rejects_incomplete_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "scene"
            sample = write_source_sample(source / "1", target_index=1)
            record_path = sample / "record.json"
            record = json.loads(record_path.read_text())
            record.pop("sequence_id")
            record_path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                archive_samples(source, target, group_id="1", layout="flat")

    def test_group_and_start_index_are_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "scene"
            write_source_sample(source / "1", group_id="1", target_index=1)
            with self.assertRaises(ValueError):
                archive_samples(source, target, group_id="2", layout="flat")
            with self.assertRaises(ValueError):
                archive_samples(source, target, group_id="1",
                                start_index=2, layout="flat")

    def test_cli_flat_layout_uses_record_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "collect_data"
            target = root / "scene"
            for index in range(1, 6):
                write_source_sample(source / str(index), target_index=index)
            result = self.run_cli(
                "--source-dir", source, "--target-dir", target,
                "--target-name", "1", "--layout", "flat")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                sorted(path.name for path in target.iterdir()),
                [scene_sequence_name("1", index) for index in range(1, 6)])


if __name__ == "__main__":
    unittest.main()
