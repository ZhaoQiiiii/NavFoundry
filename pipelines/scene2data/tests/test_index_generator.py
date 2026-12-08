import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "tools" / "data_manager" / "index_generator.py"
sys.path.insert(0, str(ROOT / "tools" / "data_manager"))

from index_generator import (  # noqa: E402
    IndexGenerationError, load_start_pose, parse_goal_pose, require_published,
)
try:
    from tests.test_sample_summary import write_trajectory_sample  # noqa: E402
except ImportError:  # discover -s tests imports top-level modules
    from test_sample_summary import write_trajectory_sample  # noqa: E402


def write_task(root, goal_position=(4.0, 5.0, 6.0), color=False):
    root = write_trajectory_sample(root, frames=1)
    np.savez(
        root / "trajectory.npz",
        p=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        v=np.zeros((1, 3), dtype=np.float32),
        a=np.zeros((1, 3), dtype=np.float32),
        j=np.zeros((1, 3), dtype=np.float32),
        q=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )
    (root / "goal.json").write_text(json.dumps({
        "frame": "world",
        "position": list(goal_position),
        "orientation": [1.0, 0.0, 0.0, 0.0],
    }))
    (root / "record.json").write_text(json.dumps({
        "schema": "zero-foundry/sample-v1", "status": "ok",
        "frames": 1, "rgb_frames": 0, "depth_frames": 1,
        "record_color": 0, "record_depth": 1, "exit_code": 0}))
    if color:
        np.save(root / "rgb.npy",
                np.zeros((1, 4, 5, 3), dtype=np.uint8))
        record = json.loads((root / "record.json").read_text())
        record.update({"rgb_frames": 1, "record_color": 1})
        (root / "record.json").write_text(json.dumps(record))
    return root


class IndexGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_goal_pose_from_goal_json(self):
        pose = parse_goal_pose(write_task(self.root))
        np.testing.assert_allclose(pose, [4, 5, 6, 0, 0, 0, 1])

    def test_start_pose_comes_from_trajectory(self):
        pose = load_start_pose(write_task(self.root))
        np.testing.assert_allclose(pose, [1, 2, 3, 0, 0, 0, 1])

    def test_unpublished_record_is_rejected(self):
        write_task(self.root)
        (self.root / "record.json").write_text('{"status":"failed"}')
        with self.assertRaisesRegex(IndexGenerationError, "unpublished"):
            require_published(self.root)

    def test_missing_goal_is_rejected(self):
        write_task(self.root)
        (self.root / "goal.json").unlink()
        with self.assertRaisesRegex(IndexGenerationError, "goal"):
            parse_goal_pose(self.root)

    def test_missing_meta_is_rejected(self):
        write_task(self.root)
        (self.root / "meta.json").unlink()
        with self.assertRaisesRegex(IndexGenerationError, "meta"):
            parse_goal_pose(self.root)

    def test_missing_depth_is_rejected(self):
        write_task(self.root)
        (self.root / "depth.npy").unlink()
        with self.assertRaisesRegex(IndexGenerationError, "unpublished"):
            require_published(self.root)

    def test_unknown_schema_is_rejected(self):
        write_task(self.root)
        record_path = self.root / "record.json"
        record = json.loads(record_path.read_text())
        record["schema"] = "other/sample-v0"
        record_path.write_text(json.dumps(record))
        with self.assertRaisesRegex(IndexGenerationError, "unpublished"):
            require_published(self.root)

    def test_non_unit_goal_quaternion_is_rejected(self):
        write_task(self.root)
        goal_path = self.root / "goal.json"
        goal = json.loads(goal_path.read_text())
        goal["orientation"] = [2.0, 0.0, 0.0, 0.0]
        goal_path.write_text(json.dumps(goal))
        with self.assertRaisesRegex(IndexGenerationError, "unpublished"):
            require_published(self.root)

    def test_zero_goal_quaternion_is_rejected(self):
        write_task(self.root)
        goal_path = self.root / "goal.json"
        goal = json.loads(goal_path.read_text())
        goal["orientation"] = [0.0, 0.0, 0.0, 0.0]
        goal_path.write_text(json.dumps(goal))
        with self.assertRaisesRegex(
                IndexGenerationError, "zero goal orientation"):
            parse_goal_pose(self.root)

    def test_record_count_mismatch_is_rejected(self):
        write_task(self.root)
        record_path = self.root / "record.json"
        record = json.loads(record_path.read_text())
        record["frames"] = 2
        record_path.write_text(json.dumps(record))
        with self.assertRaisesRegex(IndexGenerationError, "unpublished"):
            require_published(self.root)

    def test_status_only_json_cannot_publish(self):
        write_task(self.root)
        (self.root / "record.json").write_text('{"status":"ok"}')
        with self.assertRaisesRegex(IndexGenerationError, "unpublished"):
            require_published(self.root)

    def test_emits_group_to_target_without_execution(self):
        scene = self.root / "scene_a"
        for index in range(1, 6):
            write_task(scene / "1" / str(index),
                       goal_position=(float(index), 0.0, 0.0),
                       color=True)
        result = subprocess.run([
            sys.executable, str(INDEX), "--scene_dir", str(scene),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads((scene / "training_index.json").read_text())
        self.assertIn("Group 1", data)
        self.assertNotIn("Execution 1", data["Group 1"])
        self.assertIn("Start", data["Group 1"])
        self.assertEqual(
            sorted(k for k in data["Group 1"] if k.startswith("Target")),
            ["Target 1", "Target 2", "Target 3", "Target 4", "Target 5"])
        self.assertEqual(
            data["Group 1"]["Target 1"]["ImagePath"],
            "scene_a/1/1/rgb.npy",
        )
        self.assertNotIn("Prompt", data["Group 1"]["Target 1"])

    def test_cli_rejects_unpublished_sample(self):
        scene = self.root / "scene_a"
        write_task(scene / "1" / "1")
        (scene / "1" / "1" / "record.json").write_text(
            '{"status":"failed"}')
        result = subprocess.run([
            sys.executable, str(INDEX), "--scene_dir", str(scene),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertFalse((scene / "training_index.json").exists())

    def test_cli_rejects_missing_goal(self):
        scene = self.root / "scene_a"
        write_task(scene / "1" / "1")
        (scene / "1" / "1" / "goal.json").unlink()
        result = subprocess.run([
            sys.executable, str(INDEX), "--scene_dir", str(scene),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertFalse((scene / "training_index.json").exists())

    def test_cli_start_pose_comes_from_first_sample(self):
        scene = self.root / "scene_a"
        write_task(scene / "1" / "1")
        result = subprocess.run([
            sys.executable, str(INDEX), "--scene_dir", str(scene),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads((scene / "training_index.json").read_text())
        self.assertEqual(
            data["Group 1"]["Start"]["AbsPose"],
            "1.0000 2.0000 3.0000 0.0000 0.0000 0.0000 1.0000")


if __name__ == "__main__":
    unittest.main()
