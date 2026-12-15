import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from sample_layout import (  # noqa: E402
    SceneLayoutError,
    list_scene_samples,
    scene_sequence_name,
)

SAMPLE_SCHEMA = "zero-foundry/sample-v1"


def write_record(directory, identity=None, status="ok", exit_code=0):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = {"schema": SAMPLE_SCHEMA, "status": status, "exit_code": exit_code}
    if identity is not None:
        record.update(identity)
    (directory / "record.json").write_text(
        json.dumps(record), encoding="utf-8")


class SampleLayoutTests(unittest.TestCase):
    def test_names_allow_group_zero_and_large_indices(self):
        self.assertEqual(scene_sequence_name("0", 1), "g000_t001")
        self.assertEqual(
            scene_sequence_name("1000", 1001), "g1000_t1001")
        with self.assertRaises(SceneLayoutError):
            scene_sequence_name("5", None)

    def test_flat_and_grouped_discovery_share_identity(self):
        identity = {"group_id": "1", "target_index": 1,
                    "sequence_id": "g001_t001"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flat_scene = root / "flat_scene"
            write_record(flat_scene / "g001_t001", identity)
            grouped_scene = root / "grouped_scene"
            write_record(grouped_scene / "1" / "1", identity)

            flat = list_scene_samples(flat_scene)
            grouped = list_scene_samples(grouped_scene)

            self.assertEqual(len(flat), 1)
            self.assertEqual(len(grouped), 1)
            for key in ("sequence_id", "group_id", "target_index",
                        "published", "problem"):
                self.assertEqual(flat[0][key], grouped[0][key])
            self.assertEqual(flat[0]["layout"], "flat")
            self.assertEqual(grouped[0]["layout"], "grouped")
            self.assertEqual(flat[0]["sequence_id"], identity["sequence_id"])

    def test_record_identity_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            write_record(scene / "g001_t002", {
                "group_id": "1", "target_index": 1,
                "sequence_id": "g001_t001"})
            with self.assertRaises(SceneLayoutError):
                list_scene_samples(scene)

        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            write_record(scene / "1" / "2", {
                "group_id": "2", "target_index": 2,
                "sequence_id": "g002_t002"})
            with self.assertRaises(SceneLayoutError):
                list_scene_samples(scene)


    def test_missing_record_reserves_index_but_is_unpublished(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            (scene / "g001_t003").mkdir(parents=True)
            rows = list_scene_samples(scene)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["group_id"], "1")
            self.assertEqual(row["target_index"], 3)
            self.assertIsNone(row["record"])
            self.assertFalse(row["published"])
            self.assertIsNotNone(row["problem"])

    def test_duplicate_published_identity_is_not_counted_twice(self):
        identity = {"group_id": "1", "target_index": 1,
                    "sequence_id": "g001_t001"}
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            write_record(scene / "g001_t001", identity)
            write_record(scene / "1" / "1", identity)
            with self.assertRaises(SceneLayoutError):
                list_scene_samples(scene)

    def test_group_filter_ignores_reports_and_other_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            for group in ("1", "2"):
                write_record(scene / scene_sequence_name(group, 1), {
                    "group_id": group, "target_index": 1,
                    "sequence_id": scene_sequence_name(group, 1)})
            (scene / "reports").mkdir()
            (scene / "reports" / "summary.json").write_text("{}")
            (scene / "review").mkdir()
            (scene / "temp_001").mkdir()
            rows = list_scene_samples(scene, group_id="1")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["group_id"], "1")
            self.assertEqual(rows[0]["layout"], "flat")
            self.assertEqual(len(list_scene_samples(scene)), 2)
            self.assertTrue(all(row["layout"] == "flat"
                                for row in list_scene_samples(scene)))

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene"
            outside = root / "outside"
            write_record(outside, {"group_id": "1", "target_index": 1,
                                   "sequence_id": "g001_t001"})
            scene.mkdir()
            (scene / "g001_t001").symlink_to(outside)
            with self.assertRaises(SceneLayoutError):
                list_scene_samples(scene)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene"
            sample = scene / "g001_t002"
            sample.mkdir(parents=True)
            outside = root / "outside.json"
            outside.write_text("{}")
            (sample / "record.json").symlink_to(outside)
            with self.assertRaises(SceneLayoutError):
                list_scene_samples(scene)


if __name__ == "__main__":
    unittest.main()
