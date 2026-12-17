import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from sample_summary import SampleAccessError, require_published  # noqa: E402
try:
    from tests.test_sample_summary import write_trajectory_sample  # noqa: E402
except ImportError:  # discover -s tests imports top-level modules
    from test_sample_summary import write_trajectory_sample  # noqa: E402


def write_published_sample(root, frames=1):
    root = write_trajectory_sample(root, frames=frames)
    (root / "record.json").write_text(json.dumps({
        "schema": "zero-foundry/sequence", "status": "ok",
        "frames": frames, "rgb_frames": 0, "depth_frames": frames,
        "record_color": False, "record_depth": True, "exit_code": 0,
    }), encoding="utf-8")
    return root


class RequirePublishedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_accepts_published_sample(self):
        require_published(write_published_sample(self.root))

    def test_rejects_missing_record(self):
        write_trajectory_sample(self.root, frames=1)
        with self.assertRaisesRegex(SampleAccessError, "unpublished"):
            require_published(self.root)

    def test_rejects_unpublished_status(self):
        write_published_sample(self.root)
        record_path = self.root / "record.json"
        record = json.loads(record_path.read_text())
        record["status"] = "failed"
        record_path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(SampleAccessError, "unpublished"):
            require_published(self.root)

    def test_rejects_unknown_schema(self):
        write_published_sample(self.root)
        record_path = self.root / "record.json"
        record = json.loads(record_path.read_text())
        record["schema"] = "other/sample-v0"
        record_path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(SampleAccessError, "unpublished"):
            require_published(self.root)

    def test_rejects_record_count_mismatch(self):
        write_published_sample(self.root)
        record_path = self.root / "record.json"
        record = json.loads(record_path.read_text())
        record["frames"] = 2
        record_path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(SampleAccessError, "unpublished"):
            require_published(self.root)

    def test_rejects_missing_depth(self):
        write_published_sample(self.root)
        (self.root / "depth.npy").unlink()
        with self.assertRaisesRegex(SampleAccessError, "unpublished"):
            require_published(self.root)

    def test_rejects_status_only_record(self):
        write_published_sample(self.root)
        (self.root / "record.json").write_text(
            '{"status":"ok"}', encoding="utf-8")
        with self.assertRaisesRegex(SampleAccessError, "unpublished"):
            require_published(self.root)


if __name__ == "__main__":
    unittest.main()
