"""导航实验记录与结果归类。"""

import importlib.util
import json
import os
import stat
import subprocess
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RECORD_RUN = REPO_ROOT / "pipelines/scene2data/tools/navigation_eval/record_run.py"
PUB_GOAL = REPO_ROOT / "pipelines/scene2data/tools/data_collection/pub_goal.py"
COLLECT_GROUP = REPO_ROOT / "pipelines/scene2data/scripts/container/collect_group.sh"
COLLECT_SCENE = REPO_ROOT / "pipelines/scene2data/scripts/container/collect_scene.sh"


def load_record_module():
    spec = importlib.util.spec_from_file_location("record_run_under_test", RECORD_RUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_events(run_dir, events):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def write_odom(run_dir, rows=2):
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [",".join(load_record_module().ODOM_HEADER)]
    for index in range(rows):
        lines.append(
            f"1000.{index},1000.{index},0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0"
        )
    (run_dir / "odom.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_collection(run_dir, **overrides):
    payload = {
        "schema": "zero-foundry/collection-run-v1",
        "run_id": run_dir.name,
        "scene_name": "scene",
        "scene_key": "key",
        "group_id": "1",
        "cycle": 1,
        "exit_code": 0,
        "status": "complete",
        "started_at": "2026-12-05T10:00:00+0800",
        "finished_at": "2026-12-05T10:01:00+0800",
    }
    payload.update(overrides)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "collection.json").write_text(json.dumps(payload), encoding="utf-8")


def goal_event(event, requested=(1.0, 2.0, 3.0), adjusted=None, target_index=0, details=None):
    payload = {
        "schema": "zero-foundry/navigation-event-v1",
        "run_id": "run",
        "target_index": target_index,
        "event": event,
        "requested": {"x": requested[0], "y": requested[1], "z": requested[2], "yaw": 0.0},
        "adjusted": None if adjusted is None else {"x": adjusted[0], "y": adjusted[1], "z": adjusted[2]},
        "stamp": 1000.0,
    }
    if details:
        payload["details"] = details
    return payload


class EventSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_record_module()

    def test_build_event_keeps_requested_and_adjusted_separate(self):
        event = self.module.build_event(
            "goal_adjusted",
            run_id="run-1",
            target_index=3,
            requested={"x": 1.0, "y": 2.0, "z": 3.0},
            adjusted={"x": 1.5, "y": 2.0, "z": 3.0},
            details={"offset": 0.5},
            stamp=123.0,
        )
        self.assertEqual(event["schema"], "zero-foundry/navigation-event-v1")
        self.assertEqual(event["run_id"], "run-1")
        self.assertEqual(event["target_index"], 3)
        self.assertEqual(event["requested"]["x"], 1.0)
        self.assertEqual(event["adjusted"]["x"], 1.5)
        self.assertEqual(event["details"]["offset"], 0.5)

    def test_odom_row_has_raw_stamp_position_velocity_and_recv_time(self):
        module = self.module
        odom = types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(to_sec=lambda: 10.5)),
            pose=types.SimpleNamespace(
                pose=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=1.0, y=2.0, z=3.0),
                    orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            ),
            twist=types.SimpleNamespace(
                twist=types.SimpleNamespace(
                    linear=types.SimpleNamespace(x=0.1, y=0.2, z=0.3)
                )
            ),
        )
        row = module.format_odom_row(odom, recv_time=11.0)
        self.assertEqual(len(row), len(module.ODOM_HEADER))
        values = dict(zip(module.ODOM_HEADER, row))
        self.assertEqual(float(values["stamp"]), 10.5)
        self.assertEqual(float(values["recv_time"]), 11.0)
        self.assertEqual(float(values["vz"]), 0.3)

    def test_write_run_metadata_records_task_and_offset_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "task.txt"
            offset = root / "offset.txt"
            task.write_text("0 0 0 0 0 0 0\n", encoding="utf-8")
            offset.write_text("0.1 0.2 0.0\n", encoding="utf-8")
            out = root / "run"
            module = self.module
            module.write_run_metadata(out, run_id="run-1", task=task, offset=offset, odom_topic="/odom")
            payload = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["run_id"], "run-1")
            self.assertEqual(payload["task_file"], str(task))
            self.assertEqual(len(payload["task_sha256"]), 64)
            self.assertEqual(payload["recorder_status"], "running")


class ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_record_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reached_requested_and_adjusted_are_classified_separately(self):
        run = self.root / "runs" / "run_requested"
        write_events(run, [goal_event("goal_published"), goal_event("reached", details={"adjusted": False})])
        write_odom(run)
        write_collection(run)
        result = self.module.classify_run(run)
        self.assertEqual(result["attempts"][0]["result"], "reached_requested")
        self.assertEqual(result["attempts"][0]["requested"]["x"], 1.0)

        adjusted = self.root / "runs" / "run_adjusted"
        write_events(
            adjusted,
            [
                goal_event("goal_published"),
                goal_event("goal_adjusted", adjusted=(2.0, 2.0, 3.0), details={"offset": 1.0}),
                goal_event("reached", adjusted=(2.0, 2.0, 3.0), details={"adjusted": True}),
            ],
        )
        write_odom(adjusted)
        write_collection(adjusted)
        result = self.module.classify_run(adjusted)
        attempt = result["attempts"][0]
        self.assertEqual(attempt["result"], "reached_adjusted")
        self.assertEqual(attempt["requested"]["x"], 1.0)
        self.assertEqual(attempt["adjusted"]["x"], 2.0)

    def test_first_failure_is_not_overwritten_by_later_success(self):
        runs = self.root / "runs"
        first = runs / "g1_c1"
        write_events(first, [goal_event("goal_published")])
        write_odom(first)
        write_collection(first, cycle=1, exit_code=1, status="timeout")
        second = runs / "g1_c2"
        write_events(
            second,
            [goal_event("goal_published"), goal_event("reached", details={"adjusted": False})],
        )
        write_odom(second)
        write_collection(second, cycle=2, exit_code=0, status="complete")

        firsts = self.module.first_attempt_results(self.root)
        key = ("1", 0)
        self.assertIn(key, firsts)
        self.assertEqual(firsts[key]["result"], "timeout")
        self.assertEqual(firsts[key]["cycle"], 1)
        self.assertTrue((runs / "g1_c2").is_dir())

    def test_timeout_renderer_crash_and_interrupt_are_persistent(self):
        cases = {
            "timeout": (1, "timeout", {}),
            "renderer_failed": (5, "renderer_failed", {}),
            "planner_crash": (3, "planner_crash", {}),
            "interrupted": (130, "interrupted", {}),
        }
        for name, (code, status, _) in cases.items():
            run = self.root / "runs" / name
            write_events(run, [])
            write_odom(run)
            write_collection(run, exit_code=code, status=status)
            result = self.module.classify_run(run)
            self.assertEqual(result["attempts"][0]["result"], status, name)

    def test_missing_odom_marks_missing_data_even_with_reached_event(self):
        run = self.root / "runs" / "no_odom"
        write_events(
            run,
            [goal_event("goal_published"), goal_event("reached", details={"adjusted": False})],
        )
        write_collection(run)
        result = self.module.classify_run(run)
        self.assertTrue(result["missing_odom"])
        self.assertEqual(result["attempts"][0]["result"], "missing_data")
        self.assertTrue(result["attempts"][0]["reached_event"])

    def test_goal_abandoned_is_reported(self):
        run = self.root / "runs" / "abandoned"
        write_events(run, [goal_event("goal_published"), goal_event("goal_abandoned")])
        write_odom(run)
        write_collection(run, exit_code=1, status="failed")
        result = self.module.classify_run(run)
        self.assertEqual(result["attempts"][0]["result"], "goal_abandoned")


class LifecycleWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_record_module()

    def test_lifecycle_records_ros_and_system_monotonic_clocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lifecycle.jsonl"
            writer = self.module.LifecycleWriter(
                path, run_id="run-1", group_id="3", cycle=2, source="record_run"
            )
            writer.write("first_cloud", details={"width": 640}, ros_stamp=123.5)
            payload = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(payload["schema"], "zero-foundry/navigation-lifecycle-v1")
            self.assertEqual(payload["run_id"], "run-1")
            self.assertEqual(payload["group_id"], "3")
            self.assertEqual(payload["cycle"], 2)
            self.assertEqual(payload["event"], "first_cloud")
            self.assertEqual(payload["ros_stamp"], 123.5)
            self.assertGreater(payload["stamp"], 0)
            self.assertGreater(payload["monotonic"], 0)
            self.assertEqual(payload["details"]["width"], 640)

    def test_write_once_deduplicates_repeated_callbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lifecycle.jsonl"
            writer = self.module.LifecycleWriter(path, run_id="run-1")
            writer.write("first_odom", ros_stamp=1.0, once=True)
            writer.write("first_odom", ros_stamp=2.0, once=True)
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)


class RecordingWiringTests(unittest.TestCase):
    def test_pub_goal_publishes_structured_events_only_when_enabled(self):
        text = PUB_GOAL.read_text(encoding="utf-8")
        self.assertIn("/collection/navigation_event", text)
        self.assertIn("ZW_NAV_EVAL_DIR", text)
        self.assertIn("NavigationEventPublisher", text)
        self.assertIn("goal_published", text)
        self.assertIn("goal_adjusted", text)
        self.assertIn("goal_abandoned", text)
        self.assertIn("requested_pt", text)

    def test_reached_event_is_flushed_before_process_exit(self):
        text = PUB_GOAL.read_text(encoding="utf-8")
        self.assertIn("rospy.sleep(0.2)", text)

    def test_multi_mode_uses_one_based_waypoint_indices(self):
        text = PUB_GOAL.read_text(encoding="utf-8")
        self.assertIn("target_index=idx + 1", text)
        self.assertIn("target_index=len(targets)", text)

    def test_collect_group_waits_longer_than_recorder_master_timeout(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("recorder_tries=200", text)

    def test_collect_scene_rejects_temp_eval_dir(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn("不能位于会被清空的临时目录", text)

    def test_collect_group_starts_recorder_before_super_and_stops_it(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("record_run.py", text)
        self.assertIn("recorder_ready", text)
        self.assertIn("recorder_stop", text)
        self.assertLess(text.index("record_run.py"), text.index('launch_tmux_window "SUPER"'))
        cleanup_index = text.index("cleanup()")
        self.assertLess(cleanup_index, text.index("recorder_stop", cleanup_index))

    def test_collect_scene_creates_persistent_run_dir_and_exit_record(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn("ZW_NAV_EVAL_DIR", text)
        self.assertIn("runs", text)
        self.assertIn("collection.json", text)
        self.assertIn("finish_nav_eval_run", text)
        # 清理 collect_data 时不能碰实验目录
        self.assertNotIn('rm -rf "$ZW_NAV_EVAL_DIR"', text)
        self.assertNotIn('find "$ZW_NAV_EVAL_DIR"', text)

    def test_collect_group_emits_lifecycle_for_saver_cleanup_and_load(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        for event in (
            "lifecycle_event",
            "group_start",
            "map_load_begin",
            "map_load_ready",
            "data_saver_start",
            "data_saver_done",
            "goal_sender_done",
            "group_timeout",
            "cleanup_begin",
            "cleanup_done",
        ):
            self.assertIn(event, text, event)
        self.assertIn("lifecycle.jsonl", text)
        self.assertIn("monotonic", text)

    def test_collect_group_discovers_bag_topics_instead_of_guessing(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("rostopic list", text)
        self.assertIn("rosbag record", text)
        self.assertIn("ZW_NAV_BAG", text)

    def test_collect_scene_emits_archive_done(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn("archive_done", text)
        self.assertIn("lifecycle", text)

    def test_record_run_emits_first_cloud_odom_and_stop_events(self):
        text = RECORD_RUN.read_text(encoding="utf-8")
        self.assertIn("LifecycleWriter", text)
        self.assertIn("first_odom", text)
        self.assertIn("first_cloud", text)
        self.assertIn("fsm_traj_done", text)
        self.assertIn("recorder_ready", text)
        self.assertIn("recorder_stopped", text)


if __name__ == "__main__":
    unittest.main()
