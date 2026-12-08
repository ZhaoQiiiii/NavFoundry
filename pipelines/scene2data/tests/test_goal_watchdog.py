"""Goal Sender 无进展看门狗与目标失败记录。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "data_collection"
sys.path.insert(0, str(TOOLS))

from goal_watchdog import (  # noqa: E402
    GOAL_UNREACHABLE_EXIT,
    GoalStallWatchdog,
    record_target_failure,
)


class GoalStallWatchdogTests(unittest.TestCase):
    def test_fires_after_timeout_without_progress(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, progress_epsilon=0.05, speed_threshold=0.05)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(5.0, 0.0, 1.0))
        self.assertFalse(watchdog.update(5.0, 0.0, 9.9))
        self.assertTrue(watchdog.update(5.0, 0.0, 10.0))

    def test_progress_resets_timer(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, progress_epsilon=0.05, speed_threshold=0.05)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(10.0, 0.0, 1.0))
        self.assertFalse(watchdog.update(9.9, 0.0, 5.0))
        self.assertFalse(watchdog.update(9.9, 0.0, 14.9))
        self.assertTrue(watchdog.update(9.9, 0.0, 15.0))

    def test_high_speed_does_not_fire(self):
        watchdog = GoalStallWatchdog(
            timeout_s=2.0, progress_epsilon=0.05, speed_threshold=0.05)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(5.0, 0.5, 10.0))

    def test_reset_after_goal_adjustment(self):
        watchdog = GoalStallWatchdog(
            timeout_s=5.0, progress_epsilon=0.05, speed_threshold=0.05)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(5.0, 0.0, 4.0))
        watchdog.reset(4.0)
        self.assertFalse(watchdog.update(5.0, 0.0, 8.0))
        self.assertTrue(watchdog.update(5.0, 0.0, 9.0))

    def test_exit_code_is_distinct(self):
        self.assertEqual(GOAL_UNREACHABLE_EXIT, 42)


class TargetFailureRecordTests(unittest.TestCase):
    def test_appends_json_line_with_target_and_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "failures" / "scene.jsonl"
            record_target_failure(
                path,
                {"x": 1.0, "y": 2.0, "z": 1.5},
                "goal_stalled",
                distance=5.0,
                speed=0.0,
                scene="scene_a",
                group="1",
            )
            record_target_failure(
                path,
                {"x": 3.0, "y": 4.0, "z": 1.6},
                "fsm_abandoned",
            )
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["target"], {"x": 1.0, "y": 2.0, "z": 1.5})
            self.assertEqual(rows[0]["reason"], "goal_stalled")
            self.assertEqual(rows[0]["scene"], "scene_a")
            self.assertEqual(rows[0]["group"], "1")
            self.assertIn("recorded_at", rows[0])
            self.assertEqual(rows[1]["reason"], "fsm_abandoned")


if __name__ == "__main__":
    unittest.main()
