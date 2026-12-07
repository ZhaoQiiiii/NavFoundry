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

from index_generator import parse_goal_pose  # noqa: E402


def write_goal_events(task, goals, effective=None, waypoints=None):
    events = []
    for index, position in enumerate(goals):
        details = {
            "goal_id": "g%d" % (index + 1),
            "source": "raw",
            "position": list(position),
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "orientation_order": "xyzw",
        }
        if effective is not None:
            details["effective"] = effective[index]
        if waypoints is not None:
            details.pop("position", None)
            details["waypoints"] = list(waypoints[index])
        events.append({
            "event": "goal",
            "stamp_ns": index,
            "details": details,
        })
    (task / "events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8")


def write_sample(task, goals=None, *, color=True, status="ok",
                 effective=None, waypoints=None, frames=2):
    task.mkdir(parents=True)
    np.save(task / "state.npy",
            np.zeros((frames, 12), dtype=np.float32))
    np.save(task / "quat.npy",
            np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (frames, 1)))
    np.save(task / "timestamps.npy",
            np.arange(frames, dtype=np.float64) / 30.0)
    if color:
        np.save(task / "rgb.npy",
                np.zeros((frames, 4, 5, 3), dtype=np.uint8))
    (task / "saver_result.json").write_text(
        json.dumps({"status": status}), encoding="utf-8")
    if goals is not None:
        write_goal_events(task, goals, effective=effective,
                          waypoints=waypoints)


class IndexGeneratorTests(unittest.TestCase):
    def test_emits_group_to_target_without_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene_a"
            for index in range(1, 6):
                write_sample(scene / "1" / str(index), [[float(index), 0, 0]])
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

    def test_parse_goal_pose_prefers_effective_goal(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp) / "target"
            write_sample(
                task, [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                effective=[True, False])
            pose = parse_goal_pose(task)
            np.testing.assert_allclose(pose[:3], [1.0, 0.0, 0.0])

    def test_parse_goal_pose_falls_back_to_last_goal(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp) / "target"
            write_sample(
                task, [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
            pose = parse_goal_pose(task)
            np.testing.assert_allclose(pose[:3], [2.0, 0.0, 0.0])

    def test_continuous_waypoints_use_last_waypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp) / "target"
            write_sample(
                task, [[0.0, 0.0, 0.0]],
                waypoints=[[
                    [1.0, 0.0, 0.0],
                    [3.0, 4.0, 0.0],
                ]])
            pose = parse_goal_pose(task)
            np.testing.assert_allclose(pose[:3], [3.0, 4.0, 0.0])

    def test_unpublished_sample_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene_a"
            write_sample(scene / "1" / "1", [[1.0, 0.0, 0.0]],
                         status="failed")
            result = subprocess.run([
                sys.executable, str(INDEX), "--scene_dir", str(scene),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertFalse((scene / "training_index.json").exists())

    def test_missing_goal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene_a"
            write_sample(scene / "1" / "1")
            result = subprocess.run([
                sys.executable, str(INDEX), "--scene_dir", str(scene),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertFalse((scene / "training_index.json").exists())

    def test_start_pose_comes_from_first_sample_state_and_quat(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene_a"
            task = scene / "1" / "1"
            write_sample(task, [[2.0, 0.0, 0.0]])
            np.save(task / "state.npy",
                    np.tile(np.array([1, 2, 3] + [0] * 9,
                                     dtype=np.float32), (2, 1)))
            np.save(task / "quat.npy",
                    np.tile(np.array([1, 0, 0, 0],
                                     dtype=np.float32), (2, 1)))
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
