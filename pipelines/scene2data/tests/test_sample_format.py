import json
import subprocess
import unittest
from pathlib import Path

import numpy as np

try:
    from tests.test_run_data_saver import DataSaverWrapperHarness
except ImportError:  # discover -s tests imports top-level modules
    from test_run_data_saver import DataSaverWrapperHarness

COLLECTION = Path(__file__).resolve().parents[1]
RECORD_STATUS = COLLECTION / "runtime/utils/record_status.sh"
RETENTION = COLLECTION / "runtime/utils/sample_retention.sh"

SAMPLE_FILES = {
    "depth.npy", "trajectory.npz", "timestamps.npy",
    "goal.json", "meta.json", "record.json",
}
LEGACY_FILES = (
    "state.npy", "quat.npy", "expert.npz", "events.jsonl",
    "frames.jsonl", "recording.json", "saver_result.json", "README.txt",
)


class SampleFormatTests(DataSaverWrapperHarness):
    def test_published_sample_has_exact_files(self):
        result = self.run_wrapper(frames=2)
        self.assertEqual(result.returncode, 0, result.stderr)
        names = {path.name for path in self.sample.iterdir()}
        self.assertEqual(names, SAMPLE_FILES)
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["schema"], "zero-foundry/sample-v1")

    def test_rows_are_aligned(self):
        result = self.run_wrapper(frames=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        depth = np.load(self.sample / "depth.npy", mmap_mode="r")
        timestamps = np.load(self.sample / "timestamps.npy")
        self.assertEqual(depth.shape[0], 3)
        self.assertEqual(timestamps.shape, (3,))
        with np.load(self.sample / "trajectory.npz") as data:
            self.assertEqual(set(data.files), {"p", "v", "a", "j", "q"})
            for key in ("p", "v", "a", "j"):
                self.assertEqual(data[key].shape, (3, 3), key)
            self.assertEqual(data["q"].shape, (3, 4))
        self.assertTrue(bool(np.all(np.diff(timestamps) > 0)))

    def test_rgb_sample_has_seven_files(self):
        result = self.run_wrapper(frames=2, record_color=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        names = {path.name for path in self.sample.iterdir()}
        self.assertEqual(names, SAMPLE_FILES | {"rgb.npy"})
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["rgb_frames"], 2)
        self.assertEqual(record["record_color"], 1)

    def test_no_legacy_files_are_published(self):
        result = self.run_wrapper(frames=2)
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in LEGACY_FILES:
            self.assertFalse((self.sample / name).exists(), name)

    def test_failed_sample_is_never_ok(self):
        result = self.run_wrapper(fail_stage="depth")
        self.assertNotEqual(result.returncode, 0)
        record = json.loads((self.sample / "record.json").read_text())
        self.assertEqual(record["status"], "failed")


def run_sourced(helper, snippet):
    return subprocess.run(
        ["bash", "-c", 'source "$1"; ' + snippet, "_", str(helper)],
        capture_output=True, text=True,
    )


class ConsumerIntegrationTests(DataSaverWrapperHarness):
    def test_real_record_is_published_for_consumers(self):
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        status = run_sourced(
            RECORD_STATUS, 'record_is_ok "%s"' % (self.sample / "record.json"))
        self.assertEqual(status.returncode, 0,
                         status.stdout + status.stderr)
        count = run_sourced(
            RECORD_STATUS, 'count_published_samples "%s"' % (self.root / "collect_data"))
        self.assertEqual(count.returncode, 0, count.stderr)
        self.assertEqual(count.stdout.strip(), "1")

    def test_real_failed_record_is_not_published(self):
        result = self.run_wrapper(fail_stage="depth")
        self.assertNotEqual(result.returncode, 0)
        status = run_sourced(
            RECORD_STATUS, 'record_is_ok "%s"' % (self.sample / "record.json"))
        self.assertNotEqual(status.returncode, 0)
        count = run_sourced(
            RECORD_STATUS, 'count_published_samples "%s"' % (self.root / "collect_data"))
        self.assertEqual(count.stdout.strip(), "0")

    def test_retention_keeps_real_published_sample(self):
        result = self.run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        kept = run_sourced(
            RETENTION,
            'remove_incomplete_samples "%s"' % (self.root / "collect_data"))
        self.assertEqual(kept.returncode, 0, kept.stderr)
        self.assertTrue(self.sample.exists())
        self.assertTrue((self.sample / "record.json").is_file())

    def test_retention_removes_real_failed_sample(self):
        result = self.run_wrapper(fail_stage="goal")
        self.assertNotEqual(result.returncode, 0)
        run_sourced(
            RETENTION,
            'remove_incomplete_samples "%s"' % (self.root / "collect_data"))
        self.assertFalse(self.sample.exists())


if __name__ == "__main__":
    unittest.main()
