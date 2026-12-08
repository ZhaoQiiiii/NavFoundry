import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORGANIZER = ROOT / "tools" / "data_manager" / "data_organizer.py"


class DataOrganizerTests(unittest.TestCase):
    def test_flattens_samples_directly_under_target_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            target = root / "target"
            for index in range(1, 6):
                (source / str(index)).mkdir(parents=True)
                (source / str(index) / "data.csv").write_text("x\n")
            result = subprocess.run([
                sys.executable, str(ORGANIZER),
                "--source-dir", str(source),
                "--target-dir", str(target),
                "--target-name", "1",
            ], capture_output=True, text=True)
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
            result = subprocess.run([
                sys.executable, str(ORGANIZER),
                "--source-dir", str(source),
                "--target-dir", str(target),
                "--target-name", "1",
                "--start-index", "6",
            ], capture_output=True, text=True)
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
            result = subprocess.run([
                sys.executable, str(ORGANIZER),
                "--source-dir", str(source),
                "--target-dir", str(target),
                "--target-name", "1",
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(
                (target / "1" / "1" / "data.csv").read_text(), "old\n")


if __name__ == "__main__":
    unittest.main()
