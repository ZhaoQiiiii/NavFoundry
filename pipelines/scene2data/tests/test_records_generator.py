import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_manager"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from records_generator import build_records, main  # noqa: E402
try:
    from tests.test_sample_summary import write_trajectory_sample  # noqa: E402
except ImportError:  # discover -s tests imports top-level modules
    from test_sample_summary import write_trajectory_sample  # noqa: E402


def write_sample(root, *, status="ok", frames=2):
    root = write_trajectory_sample(root, frames=frames)
    group_id = root.parent.name
    target_index = int(root.name)
    (root / "record.json").write_text(json.dumps({
        "schema": "zero-foundry/sample-v1",
        "status": status,
        "dataset": "InteriorGS",
        "scene": "scene_a",
        "group_id": group_id,
        "target_index": target_index,
        "target_type": "point",
        "v_cmd_mps": 3.0,
        "config": {"path": "/tmp/config.yaml", "sha256": "abc"},
        "renderer": "gsplat",
        "simulator": "perfect_drone",
        "created_at_ns": 123,
        "frames": frames,
        "rgb_frames": 0,
        "depth_frames": frames,
        "record_color": 0,
        "record_depth": 1,
        "exit_code": 0 if status == "ok" else 2,
    }), encoding="utf-8")
    return root


class RecordsGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.scene = self.root / "InteriorGS" / "scene_a"

    def tearDown(self):
        self.tmp.cleanup()

    def test_builds_scene_records_in_numeric_order(self):
        write_sample(self.scene / "1" / "1")
        write_sample(self.scene / "1" / "2", status="failed")
        write_sample(self.scene / "2" / "10")

        payload = build_records(self.scene)

        self.assertEqual(payload["schema"], "zero-foundry/scene-records-v1")
        self.assertTrue(payload["derived"])
        self.assertEqual(payload["dataset"], "InteriorGS")
        self.assertEqual(payload["scene"], "scene_a")
        self.assertEqual(payload["target_count"], 3)
        self.assertEqual(payload["published_count"], 2)
        self.assertEqual(payload["target_type"], "point")
        self.assertEqual(payload["v_cmd_mps"], 3.0)
        self.assertEqual(payload["config"]["path"], "/tmp/config.yaml")
        self.assertEqual(
            [(entry["group_id"], entry["target_index"])
             for entry in payload["samples"]],
            [("1", 1), ("1", 2), ("2", 10)],
        )
        self.assertEqual(
            [entry["published"] for entry in payload["samples"]],
            [True, False, True],
        )
        self.assertEqual(
            payload["samples"][1]["status"], "failed")
        self.assertEqual(
            payload["samples"][1]["record"], "1/2/record.json")

    def test_missing_record_is_reported_unpublished(self):
        write_trajectory_sample(self.scene / "1" / "1", frames=2)
        payload = build_records(self.scene)
        entry = payload["samples"][0]
        self.assertEqual(entry["status"], "missing")
        self.assertFalse(entry["published"])
        self.assertEqual(payload["published_count"], 0)

    def test_invalid_record_is_reported_unpublished(self):
        write_trajectory_sample(self.scene / "1" / "1", frames=2)
        (self.scene / "1" / "1" / "record.json").write_text(
            "{oops", encoding="utf-8")
        payload = build_records(self.scene)
        entry = payload["samples"][0]
        self.assertEqual(entry["status"], "invalid")
        self.assertFalse(entry["published"])

    def test_main_writes_pretty_records_json(self):
        write_sample(self.scene / "1" / "1")
        self.assertEqual(
            main(["--scene_dir", str(self.scene)]), 0)
        output = self.scene / "records.json"
        text = output.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("{\n"))
        self.assertTrue(text.endswith("\n"))
        self.assertFalse((self.scene / "records.json.tmp").exists())
        payload = json.loads(text)
        self.assertEqual(payload["published_count"], 1)

    def test_main_rejects_missing_scene(self):
        self.assertEqual(
            main(["--scene_dir", str(self.root / "missing")]), 2)


if __name__ == "__main__":
    unittest.main()
