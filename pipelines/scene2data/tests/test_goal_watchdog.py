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
    failure_position,
    record_target_failure,
)


class GoalStallWatchdogTests(unittest.TestCase):
    def test_fires_after_timeout_without_progress(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, no_motion_timeout_s=10.0,
            progress_epsilon=0.05, speed_threshold=0.05)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(5.0, 0.0, 1.0))
        self.assertFalse(watchdog.update(5.0, 0.0, 9.9))
        self.assertTrue(watchdog.update(5.0, 0.0, 10.0))
        self.assertEqual(watchdog.reason, "goal_no_motion")

    def test_progress_resets_timer(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, no_motion_timeout_s=100.0,
            progress_epsilon=0.05, speed_threshold=0.05,
            movement_epsilon=0.05)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(10.0, 0.0, 1.0))
        self.assertFalse(watchdog.update(9.9, 0.0, 5.0))
        self.assertFalse(watchdog.update(9.9, 0.0, 14.9))
        self.assertTrue(watchdog.update(9.9, 0.0, 15.0))

    def test_high_speed_does_not_fire(self):
        watchdog = GoalStallWatchdog(
            timeout_s=2.0, no_motion_timeout_s=3.0,
            progress_epsilon=0.05, speed_threshold=0.05)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(5.0, 0.5, 10.0))

    def test_reset_after_goal_adjustment(self):
        watchdog = GoalStallWatchdog(
            timeout_s=5.0, no_motion_timeout_s=5.0,
            progress_epsilon=0.05, speed_threshold=0.05)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(5.0, 0.0, 4.0))
        watchdog.reset(4.0)
        self.assertFalse(watchdog.update(5.0, 0.0, 8.0))
        self.assertTrue(watchdog.update(5.0, 0.0, 9.0))

    def test_no_motion_fires_before_progress_timeout(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, no_motion_timeout_s=3.0,
            progress_epsilon=0.05, speed_threshold=0.05,
            movement_epsilon=0.25)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(5.0, 0.0, 1.0))
        self.assertFalse(watchdog.update(5.0, 0.0, 2.9))
        self.assertTrue(watchdog.update(5.0, 0.0, 3.0))
        self.assertEqual(watchdog.reason, "goal_no_motion")

    def test_small_approach_then_stall_uses_progress_timeout(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, no_motion_timeout_s=3.0,
            progress_epsilon=0.05, speed_threshold=0.05,
            movement_epsilon=0.25)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(5.0, 0.0, 0.1))
        self.assertFalse(watchdog.update(4.7, 0.0, 1.0))
        self.assertFalse(watchdog.update(4.7, 0.0, 10.9))
        self.assertTrue(watchdog.update(4.7, 0.0, 11.0))
        self.assertEqual(watchdog.reason, "goal_stalled")

    def test_non_finite_initial_distance_does_not_count_as_movement(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, no_motion_timeout_s=3.0,
            progress_epsilon=0.05, speed_threshold=0.05,
            movement_epsilon=0.25)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(float("inf"), float("inf"), 0.1))
        self.assertFalse(watchdog.update(10.0, 0.0, 0.2))
        self.assertTrue(watchdog.update(10.0, 0.0, 3.0))
        self.assertEqual(watchdog.reason, "goal_no_motion")

    def test_update_without_reset_initializes_progress_timer(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, no_motion_timeout_s=3.0,
            progress_epsilon=0.05, speed_threshold=0.05,
            movement_epsilon=0.01)
        self.assertFalse(watchdog.update(10.0, 0.0, 0.1))
        self.assertFalse(watchdog.update(9.98, 0.0, 0.2))

    def test_moved_then_stalled_uses_progress_timeout(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, no_motion_timeout_s=3.0,
            progress_epsilon=0.05, speed_threshold=0.05,
            movement_epsilon=0.25)
        watchdog.reset(0.0)
        self.assertFalse(watchdog.update(10.0, 0.0, 0.1))
        self.assertFalse(watchdog.update(8.0, 0.0, 1.0))
        self.assertFalse(watchdog.update(8.0, 0.0, 10.9))
        self.assertTrue(watchdog.update(8.0, 0.0, 11.0))
        self.assertEqual(watchdog.reason, "goal_stalled")

    def test_reset_clears_reason(self):
        watchdog = GoalStallWatchdog(
            timeout_s=10.0, no_motion_timeout_s=3.0,
            progress_epsilon=0.05, speed_threshold=0.05,
            movement_epsilon=0.25)
        watchdog.reset(0.0)
        self.assertTrue(watchdog.update(5.0, 0.0, 3.0))
        watchdog.reset(4.0)
        self.assertIsNone(watchdog.reason)
        self.assertFalse(watchdog.update(5.0, 0.0, 5.0))

    def test_exit_code_is_distinct(self):
        self.assertEqual(GOAL_UNREACHABLE_EXIT, 42)


class TargetFailureRecordTests(unittest.TestCase):
    def test_failure_region_prefers_target_over_drone_position(self):
        target = {"x": 9.05, "y": -0.75, "z": 1.75}
        last = {"x": 6.55, "y": -5.45, "z": 1.25}
        self.assertEqual(failure_position(None, target, last), target)
        self.assertEqual(
            failure_position({"x": 1.0, "y": 2.0, "z": 3.0}, target, last),
            {"x": 1.0, "y": 2.0, "z": 3.0})

    def test_writes_failed_targets_to_scene_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = (
                Path(tmp) / "InteriorGS" / "scene_a" / "states.json")
            record_target_failure(
                path,
                {"x": 1.0, "y": 2.0, "z": 1.5},
                "goal_stalled",
                target_type="point",
                distance=5.0,
                speed=0.0,
                scene="scene_a",
                group="1",
                target_index=3,
            )
            record_target_failure(
                path,
                {"x": 3.0, "y": 4.0, "z": 1.6},
                "fsm_abandoned",
                target_type="point",
            )
            state = json.loads(path.read_text(encoding="utf-8"))
            rows = state["collections"]["point"]["failed_targets"]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["target"], {"x": 1.0, "y": 2.0, "z": 1.5})
            self.assertEqual(rows[0]["reason"], "goal_stalled")
            self.assertEqual(rows[0]["scene"], "scene_a")
            self.assertEqual(rows[0]["group"], "1")
            self.assertEqual(rows[0]["target_index"], 3)
            self.assertIn("recorded_at", rows[0])
            self.assertEqual(rows[1]["reason"], "fsm_abandoned")


if __name__ == "__main__":
    unittest.main()
