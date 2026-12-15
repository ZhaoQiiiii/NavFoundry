import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from sample_layout import list_scene_samples, scene_sequence_name  # noqa: E402
from scene_state import (  # noqa: E402
    append_failed_target,
    clean_empty_groups,
    count_published,
    existing_targets,
    export_failed_targets,
    read_status,
    resume_info,
    scene_complete,
    update_status,
)


def write_published_sample(root, position=(1.0, 2.0, 3.0)):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    np.savez(
        root / "trajectory.npz",
        p=np.tile(np.asarray(position, dtype=np.float32), (2, 1)),
        v=np.zeros((2, 3), dtype=np.float32),
        a=np.zeros((2, 3), dtype=np.float32),
        j=np.zeros((2, 3), dtype=np.float32),
        q=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)),
    )
    (root / "goal.json").write_text(json.dumps({
        "frame": "world",
        "position": list(position),
        "orientation": [1.0, 0.0, 0.0, 0.0],
    }), encoding="utf-8")
    (root / "record.json").write_text(json.dumps({
        "schema": "zero-foundry/sample-v1",
        "status": "ok",
        "exit_code": 0,
    }), encoding="utf-8")


def write_flat_sample(scene, group_id, target_index,
                      position=(1.0, 2.0, 3.0)):
    sequence_id = scene_sequence_name(group_id, target_index)
    directory = Path(scene) / sequence_id
    write_published_sample(directory, position)
    record_path = directory / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record.update({"group_id": str(group_id), "target_index": target_index,
                   "sequence_id": sequence_id})
    record_path.write_text(json.dumps(record), encoding="utf-8")
    return directory


class SceneStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.scene = Path(self.tmp.name) / "InteriorGS" / "scene_a"

    def tearDown(self):
        self.tmp.cleanup()

    def read_state(self):
        return json.loads(
            (self.scene / "states.json").read_text(encoding="utf-8"))

    def test_update_creates_scene_state(self):
        update_status(self.scene, "point", "finished", 0, target_groups_num=1)
        state = self.read_state()
        self.assertEqual(state["schema"], "zero-foundry/scene-state-v1")
        self.assertEqual(state["dataset"], "InteriorGS")
        self.assertEqual(state["scene"], "scene_a")
        collection = state["collections"]["point"]
        self.assertEqual(collection["status"], "finished")
        self.assertEqual(collection["exit_code"], 0)
        self.assertEqual(collection["target_groups_num"], 1)
        self.assertIn("updated_at", collection)
        self.assertEqual(collection["failed_targets"], [])

    def test_missing_state_reads_as_missing(self):
        self.assertEqual(read_status(self.scene, "point"), "missing")

    def test_status_is_per_target_type(self):
        update_status(self.scene, "point", "failed", 2)
        self.assertEqual(read_status(self.scene, "point"), "failed")
        self.assertEqual(read_status(self.scene, "navigation"), "missing")

    def test_failed_targets_survive_status_updates(self):
        append_failed_target(self.scene, "point", {
            "target": {"x": 1.0, "y": 2.0, "z": 1.5},
            "reason": "goal_stalled",
            "radius_m": 2.0,
            "recorded_at": "2026-12-08T16:00:00+0800",
        })
        update_status(self.scene, "point", "partial", 1, target_groups_num=1)
        append_failed_target(self.scene, "point", {
            "target": {"x": 3.0, "y": 4.0, "z": 1.6},
            "reason": "fsm_abandoned",
            "radius_m": 2.0,
            "recorded_at": "2026-12-08T16:01:00+0800",
        })
        collection = self.read_state()["collections"]["point"]
        self.assertEqual(collection["status"], "partial")
        self.assertEqual(collection["exit_code"], 1)
        self.assertEqual(len(collection["failed_targets"]), 2)
        self.assertEqual(
            collection["failed_targets"][1]["reason"], "fsm_abandoned")

    def test_export_failed_targets_selects_target_type(self):
        for target_type in ("point", "navigation"):
            append_failed_target(self.scene, target_type, {
                "target": {"x": 1.0, "y": 2.0, "z": 1.5},
                "reason": target_type,
                "radius_m": 2.0,
                "recorded_at": "2026-12-08T16:00:00+0800",
            })
        rows = export_failed_targets(self.scene, "point")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["reason"], "point")
        self.assertEqual(rows[0]["target"], {"x": 1.0, "y": 2.0, "z": 1.5})

    def test_update_is_atomic(self):
        update_status(self.scene, "point", "failed", 2)
        self.assertFalse((self.scene / "states.json.tmp").exists())

    def test_resume_info_reports_partial_group(self):
        write_published_sample(self.scene / "1" / "1", (1.0, 2.0, 3.0))
        write_published_sample(self.scene / "1" / "2", (4.0, 5.0, 6.0))
        info = resume_info(self.scene, "point", 5)
        self.assertEqual(info["group_id"], "1")
        self.assertEqual(info["existing"], 2)
        self.assertEqual(info["remaining"], 3)
        self.assertEqual(info["max_index"], 2)
        self.assertEqual(info["start_x"], 4.0)
        self.assertEqual(info["start_y"], 5.0)
        self.assertEqual(info["start_z"], 6.0)
        self.assertAlmostEqual(info["start_yaw"], 0.0)

    def test_resume_info_returns_none_when_group_complete(self):
        for index in range(1, 3):
            write_published_sample(self.scene / "1" / str(index))
        self.assertIsNone(resume_info(self.scene, "point", 2))

    def test_ten_groups_five_targets_produce_fifty_distinct_sequences(self):
        for group in range(1, 11):
            for target in range(1, 6):
                write_flat_sample(self.scene, group, target,
                                  (float(group), float(target), 1.0))
        rows = list_scene_samples(self.scene)
        self.assertEqual(len(rows), 50)
        self.assertEqual(len({row["sequence_id"] for row in rows}), 50)
        self.assertTrue(scene_complete(self.scene, "point", 5, 10))
        self.assertFalse(scene_complete(self.scene, "point", 5, 11))
        self.assertEqual(count_published(self.scene), 50)
        self.assertEqual(count_published(self.scene, "3"), 5)

    def test_partial_flat_resume_uses_last_published_state(self):
        write_flat_sample(self.scene, 1, 1, (1.0, 2.0, 3.0))
        write_flat_sample(self.scene, 1, 2, (4.0, 5.0, 6.0))
        (self.scene / "group_001_target_003").mkdir()
        info = resume_info(self.scene, "point", 5)
        self.assertEqual(info["group_id"], "1")
        self.assertEqual(info["existing"], 2)
        self.assertEqual(info["remaining"], 3)
        self.assertEqual(info["max_index"], 3)
        self.assertEqual((info["start_x"], info["start_y"], info["start_z"]),
                         (4.0, 5.0, 6.0))

    def test_corrupt_target_reserves_number_not_resume_pose(self):
        write_flat_sample(self.scene, 1, 1, (1.0, 2.0, 3.0))
        corrupt = self.scene / "group_001_target_002"
        corrupt.mkdir()
        (corrupt / "record.json").write_text("{bad", encoding="utf-8")
        info = resume_info(self.scene, "point", 5)
        self.assertEqual(info["existing"], 1)
        self.assertEqual(info["remaining"], 4)
        self.assertEqual(info["max_index"], 2)
        self.assertEqual((info["start_x"], info["start_y"], info["start_z"]),
                         (1.0, 2.0, 3.0))

    def test_count_published_cli_prints_only_integer(self):
        write_flat_sample(self.scene, 1, 1)
        result = subprocess.run(
            [sys.executable,
             str(ROOT / "tools" / "data_collection" / "scene_state.py"),
             "count-published", "--scene-dir", str(self.scene),
             "--group-id", "1"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "1")

    def test_layout_conflict_cli_reports_nonzero(self):
        write_flat_sample(self.scene, 1, 1)
        write_published_sample(self.scene / "1" / "1")
        result = subprocess.run(
            [sys.executable,
             str(ROOT / "tools" / "data_collection" / "scene_state.py"),
             "count-published", "--scene-dir", str(self.scene)],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("layout_error", result.stderr)

    def test_clean_empty_groups_preserves_published(self):
        write_published_sample(self.scene / "1" / "1")
        (self.scene / "2" / "1").mkdir(parents=True)

        removed = clean_empty_groups(self.scene)

        self.assertEqual(removed, ["2"])
        self.assertTrue((self.scene / "1" / "1").is_dir())
        self.assertFalse((self.scene / "2").exists())

    def test_scene_complete_requires_every_group(self):
        for index in range(1, 3):
            write_published_sample(self.scene / "1" / str(index))
        write_published_sample(self.scene / "2" / "1")
        self.assertFalse(scene_complete(self.scene, "point", 2, 2))
        write_published_sample(self.scene / "2" / "2")
        self.assertTrue(scene_complete(self.scene, "point", 2, 2))

    def test_scene_complete_rejects_missing_or_empty_group(self):
        for index in range(1, 3):
            write_published_sample(self.scene / "1" / str(index))
        (self.scene / "2").mkdir()
        self.assertFalse(scene_complete(self.scene, "point", 2, 2))
        self.assertFalse(scene_complete(self.scene, "point", 2, 3))

    def test_existing_targets_returns_published_goals(self):
        write_published_sample(self.scene / "1" / "1", (1.0, 2.0, 3.0))
        write_published_sample(self.scene / "1" / "2", (4.0, 5.0, 6.0))
        (self.scene / "1" / "3").mkdir()
        rows = existing_targets(self.scene, "point", "1")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["target"], {"x": 1.0, "y": 2.0, "z": 3.0})
        self.assertEqual(rows[1]["target"], {"x": 4.0, "y": 5.0, "z": 6.0})
        self.assertEqual(rows[0]["reason"], "existing_sample")


if __name__ == "__main__":
    unittest.main()


class MissingGroupCompletionTests(unittest.TestCase):
    def test_missing_middle_group_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            for group in ("1", "2", "4"):
                for target in ("1", "2"):
                    write_published_sample(scene / group / target)
            self.assertFalse(scene_complete(scene, "point", 2, 3))

    def test_contiguous_group_zero_range_is_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            for group in ("0", "1", "2"):
                for target in ("1", "2"):
                    write_published_sample(scene / group / target)
            self.assertTrue(scene_complete(scene, "point", 2, 3))
