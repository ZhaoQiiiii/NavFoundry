import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_manager"))
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))
sys.path.insert(0, str(ROOT / "tests"))

import migrate_scene_layout as migration  # noqa: E402
from migrate_scene_layout import migrate_scene_layout  # noqa: E402
from test_sample_summary import write_trajectory_sample  # noqa: E402


def write_sample(directory, group_id=None, target_index=None,
                 sequence_id=None):
    directory = Path(directory)
    write_trajectory_sample(directory, frames=3)
    record = {
        "schema": "zero-foundry/sample-v1", "status": "ok",
        "exit_code": 0, "frames": 3, "rgb_frames": 0, "depth_frames": 3,
        "record_color": 0, "record_depth": 1,
    }
    if group_id is not None:
        record["group_id"] = str(group_id)
        record["target_index"] = target_index
        record["sequence_id"] = sequence_id
    (directory / "record.json").write_text(
        json.dumps(record), encoding="utf-8")
    return directory


def file_hashes(root):
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(
            path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class MigrateSceneLayoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.scene = self.root / "datasets" / "InteriorGS" / "scene_a"
        write_sample(self.scene / "1" / "1")
        write_sample(self.scene / "1" / "2")
        (self.scene / "1" / "3").mkdir(parents=True)  # unpublished residue
        (self.scene / "states.json").write_text(json.dumps({
            "schema": "zero-foundry/scene-state-v1",
            "dataset": "InteriorGS", "scene": "scene_a",
            "collections": {"point": {
                "status": "finished", "exit_code": 0,
                "target_groups_num": 1,
                "failed_targets": [{"reason": "goal_unreachable"}],
            }},
        }), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_dry_run_plans_without_writing(self):
        before = file_hashes(self.scene)
        output = self.root / "output"
        result = migrate_scene_layout(self.scene, output)
        self.assertEqual(result["mode"], "dry-run")
        self.assertFalse(output.exists())
        self.assertEqual(len(result["planned"]), 2)
        self.assertEqual(len(result["skipped"]), 1)
        self.assertEqual(result["array_hashes_verified"], 0)
        self.assertIn("group_001_target_001", [
            Path(item["destination"]).name for item in result["planned"]])
        self.assertEqual(file_hashes(self.scene), before)

    def test_apply_requires_output_quota_and_disjoint_roots(self):
        with self.assertRaises(ValueError):
            migrate_scene_layout(self.scene, None, apply=True)
        with self.assertRaises(ValueError):
            migrate_scene_layout(self.scene, self.root / "output", apply=True)
        with self.assertRaises(ValueError):
            migrate_scene_layout(self.scene, self.scene / "inside",
                                 apply=True, expected_groups=1,
                                 targets_per_group=2)
        with self.assertRaises(ValueError):
            migrate_scene_layout(self.scene, self.scene.parent, apply=True,
                                 expected_groups=1, targets_per_group=2)

    def test_apply_copies_grouped_samples_to_flat_and_keeps_source(self):
        before = file_hashes(self.scene)
        output = self.root / "output"
        result = migrate_scene_layout(
            self.scene, output, apply=True, expected_groups=1,
            targets_per_group=2)
        self.assertEqual(result["mode"], "apply")
        self.assertGreaterEqual(result["array_hashes_verified"], 2)
        target = output / "InteriorGS" / "scene_a"
        self.assertTrue(target.is_dir())
        self.assertEqual(
            sorted(path.name for path in target.iterdir()
                   if path.is_dir()),
            ["group_001_target_001", "group_001_target_002"])
        record = json.loads(
            (target / "group_001_target_001" / "record.json").read_text(
                encoding="utf-8"))
        self.assertEqual(record["group_id"], "1")
        self.assertEqual(record["target_index"], 1)
        self.assertEqual(record["sequence_id"], "group_001_target_001")
        records = json.loads(
            (target / "records.json").read_text(encoding="utf-8"))
        self.assertEqual(records["schema"], "zero-foundry/scene-records-v2")
        self.assertEqual(records["published_count"], 2)
        self.assertEqual(file_hashes(self.scene), before)
        self.assertTrue((self.scene / "1" / "3").is_dir())

    def test_insufficient_quota_marks_target_partial(self):
        output = self.root / "output"
        migrate_scene_layout(
            self.scene, output, apply=True, expected_groups=1,
            targets_per_group=5)
        target = output / "InteriorGS" / "scene_a"
        states = json.loads(
            (target / "states.json").read_text(encoding="utf-8"))
        self.assertEqual(states["collections"]["point"]["status"], "partial")
        self.assertEqual(states["collections"]["point"]["exit_code"], 1)
        self.assertEqual(
            states["collections"]["point"]["failed_targets"],
            [{"reason": "goal_unreachable"}])

    def test_met_quota_keeps_finished_state(self):
        output = self.root / "output"
        migrate_scene_layout(
            self.scene, output, apply=True, expected_groups=1,
            targets_per_group=2)
        states = json.loads(
            (output / "InteriorGS" / "scene_a" / "states.json").read_text(
                encoding="utf-8"))
        self.assertEqual(states["collections"]["point"]["status"], "finished")

    def test_existing_target_is_rejected(self):
        output = self.root / "output"
        target = output / "InteriorGS" / "scene_a"
        target.mkdir(parents=True)
        (target / "payload.bin").write_bytes(b"old")
        with self.assertRaises(ValueError):
            migrate_scene_layout(
                self.scene, output, apply=True, expected_groups=1,
                targets_per_group=2)
        self.assertEqual((target / "payload.bin").read_bytes(), b"old")

    def test_copy_failure_leaves_no_target_and_no_source_change(self):
        before = file_hashes(self.scene)
        output = self.root / "output"
        original = shutil.copytree
        calls = {"count": 0}

        def failing_copy(source, destination, *args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError("injected copy failure")
            return original(source, destination, *args, **kwargs)

        migration.shutil.copytree = failing_copy
        try:
            with self.assertRaises(OSError):
                migrate_scene_layout(                    self.scene, output, apply=True, expected_groups=1,
                    targets_per_group=2)
        finally:
            migration.shutil.copytree = original
        self.assertFalse((output / "InteriorGS" / "scene_a").exists())
        self.assertEqual(list((output / "InteriorGS").glob(".staging-*")), [])
        self.assertEqual(file_hashes(self.scene), before)

    def test_hash_mismatch_leaves_no_target(self):
        output = self.root / "output"
        original = migration.file_sha256
        calls = {"count": 0}

        def failing_hash(path):
            if Path(path).name == "timestamps.npy":
                calls["count"] += 1
                if calls["count"] >= 2:
                    return "0" * 64
            return original(path)

        migration.file_sha256 = failing_hash
        try:
            with self.assertRaises(ValueError):
                migrate_scene_layout(
                    self.scene, output, apply=True, expected_groups=1,
                    targets_per_group=2)
        finally:
            migration.file_sha256 = original
        self.assertFalse((output / "InteriorGS" / "scene_a").exists())

    def test_preview_failure_keeps_published_scene(self):
        output = self.root / "output"
        original = migration.write_preview

        def failing_preview(*args, **kwargs):
            raise OSError("injected preview failure")

        migration.write_preview = failing_preview
        try:
            result = migrate_scene_layout(
                self.scene, output, apply=True, expected_groups=1,
                targets_per_group=2)
        finally:
            migration.write_preview = original
        target = output / "InteriorGS" / "scene_a"
        self.assertTrue((target / "group_001_target_001").is_dir())
        self.assertIn("preview_error", result)
        self.assertIn("preview", result["preview_error"])


if __name__ == "__main__":
    unittest.main()


class MigrateContractTests(MigrateSceneLayoutTests):
    def test_incomplete_contract_sample_is_rejected(self):
        broken = self.root / "broken" / "InteriorGS" / "scene_a"
        write_sample(broken / "1" / "1")
        (broken / "1" / "1" / "depth.npy").unlink()
        output = self.root / "output-contract"
        with self.assertRaises(ValueError):
            migrate_scene_layout(
                broken, output, apply=True, expected_groups=1,
                targets_per_group=1)
        self.assertFalse((output / "InteriorGS" / "scene_a").exists())

    def test_records_json_uses_final_scene_name(self):
        output = self.root / "output-records"
        migrate_scene_layout(
            self.scene, output, apply=True, expected_groups=1,
            targets_per_group=2)
        records = json.loads(
            (output / "InteriorGS" / "scene_a" / "records.json").read_text(
                encoding="utf-8"))
        self.assertEqual(records["scene"], "scene_a")
        self.assertEqual(records["dataset"], "InteriorGS")

    def test_quota_is_checked_per_group_not_only_in_total(self):
        for target in range(3, 7):
            write_sample(self.scene / "1" / str(target))
        for target in range(1, 5):
            write_sample(self.scene / "2" / str(target))
        output = self.root / "output-quota"
        migrate_scene_layout(
            self.scene, output, apply=True, expected_groups=2,
            targets_per_group=5)
        states = json.loads(
            (output / "InteriorGS" / "scene_a" / "states.json").read_text(
                encoding="utf-8"))
        self.assertEqual(states["collections"]["point"]["status"], "partial")

    def test_quota_met_for_every_group_keeps_finished(self):
        for target in range(3, 6):
            write_sample(self.scene / "1" / str(target))
        for target in range(1, 6):
            write_sample(self.scene / "2" / str(target))
        output = self.root / "output-quota-ok"
        migrate_scene_layout(
            self.scene, output, apply=True, expected_groups=2,
            targets_per_group=5)
        states = json.loads(
            (output / "InteriorGS" / "scene_a" / "states.json").read_text(
                encoding="utf-8"))
        self.assertEqual(states["collections"]["point"]["status"], "finished")
