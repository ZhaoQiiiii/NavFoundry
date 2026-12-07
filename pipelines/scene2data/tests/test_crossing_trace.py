"""穿面 trace 的查询分类、快照一致性与命令归属。"""

import importlib.util
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PARSER = REPO_ROOT / "pipelines/scene2data/tools/navigation_eval/crossing_trace.py"
ANALYZER = REPO_ROOT / "pipelines/scene2data/tools/navigation_eval/analyze_crossing_trace.py"


def load_parser():
    spec = importlib.util.spec_from_file_location("crossing_trace_parser", PARSER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_analyzer():
    spec = importlib.util.spec_from_file_location("crossing_trace_analyzer", ANALYZER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def query(position, actual, raw="UNKNOWN", inf="KNOWN_FREE", before=3, after=3):
    return {
        "kind": "actual_map_query",
        "position": position,
        "actual_type": actual,
        "raw_type": raw,
        "inf_type": inf,
        "map_version_before": before,
        "map_version_after": after,
        "inconsistent_snapshot": before != after,
    }


class TraceParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = load_parser()

    def test_query_classes_keep_unknown_and_out_of_map_distinct(self):
        expected = {
            "KNOWN_FREE": "free",
            "UNKNOWN": "unknown",
            "OCCUPIED": "occupied",
            "OUT_OF_MAP": "out_of_map",
        }
        for actual, name in expected.items():
            self.assertEqual(self.parser.query_class(query([0, 0, 0], actual)), name)

    def test_cross_version_query_is_inconsistent(self):
        row = query([0, 0, 0], "KNOWN_FREE", before=7, after=8)
        self.assertTrue(self.parser.is_inconsistent_snapshot(row))
        self.assertFalse(self.parser.is_inconsistent_snapshot(query([0, 0, 0], "KNOWN_FREE")))

    def test_command_without_commit_is_not_execution_evidence(self):
        command = {"trajectory_version": 4, "stamp": 10.0}
        attribution = self.parser.command_attribution(command, {})
        self.assertEqual(attribution["status"], "uncommitted_command")
        self.assertIsNone(attribution["plan_id"])

    def test_replaced_trajectory_attributes_command_to_new_version(self):
        commits = {
            1: {"trajectory_version": 1, "plan_id": 10, "start_wall_time": 8.0, "duration_s": 10.0},
            2: {"trajectory_version": 2, "plan_id": 11, "start_wall_time": 10.0, "duration_s": 10.0},
        }
        old = self.parser.command_attribution(
            {"trajectory_version": 1, "stamp": 10.5}, commits
        )
        new = self.parser.command_attribution(
            {"trajectory_version": 2, "stamp": 10.5}, commits
        )
        self.assertEqual(old["status"], "expired_commit")
        self.assertEqual(new["status"], "active_commit")
        self.assertEqual(new["plan_id"], 11)

    def test_nearby_rows_use_3d_position_bounds(self):
        rows = [query([0.0, 0.0, 0.5], "UNKNOWN"), query([5.0, 0.0, 0.5], "UNKNOWN")]
        selected = self.parser.nearby_rows(rows, [0.0, 0.0, 0.5], 0.5)
        self.assertEqual(len(selected), 1)


class DiagnosisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = load_analyzer()

    def crossing(self, stamp=10.0, point=None):
        return {
            "index": 0,
            "stamp": stamp,
            "point": point or [0.0, 0.0, 0.5],
            "face": {"orientation": "horizontal_down"},
        }

    def baseline_rows(self, actual="KNOWN_FREE", raw="UNKNOWN", before=3, after=3):
        return {
            "planner": [
                {"kind": "trajectory_committed", "plan_id": 1, "trajectory_version": 1,
                 "start_wall_time": 5.0, "duration_s": 10.0, "stamp": 5.0},
                {"kind": "actual_map_query", "plan_id": 1, "query_kind": "guide_collision_check",
                 "query_index": 2, "sample_t": 0.4, "position": [0.05, 0.0, 0.5],
                 "actual_type": actual, "raw_type": raw, "inf_type": actual,
                 "map_version_before": before, "map_version_after": after,
                 "inconsistent_snapshot": before != after, "stamp": 9.5},
            ],
            "commands": [
                {"kind": "command_emitted", "trajectory_version": 1,
                 "plan_id": 1, "position": [0.0, 0.0, 0.5], "stamp": 10.0},
            ],
            "map": [],
        }

    def test_unknown_treated_as_free_is_primary_hypothesis(self):
        result = self.analyzer.classify_crossing(
            self.crossing(), self.baseline_rows()["planner"],
            self.baseline_rows()["commands"], self.baseline_rows()["map"], radius=0.5
        )
        self.assertEqual(result["classification"], "unknown_treated_as_free")
        self.assertEqual(result["query_types"]["free"], 1)
        self.assertEqual(result["raw_unknown_count"], 1)
        self.assertEqual(result["command"]["status"], "active_commit")

    def test_occupied_query_that_was_not_rejected_is_distinct(self):
        rows = self.baseline_rows(actual="OCCUPIED", raw="OCCUPIED")
        result = self.analyzer.classify_crossing(
            self.crossing(), rows["planner"], rows["commands"], rows["map"], radius=0.5
        )
        self.assertEqual(result["classification"], "occupied_not_rejected")

    def test_cross_version_query_is_reported_before_other_hypotheses(self):
        rows = self.baseline_rows(before=3, after=4)
        result = self.analyzer.classify_crossing(
            self.crossing(), rows["planner"], rows["commands"], rows["map"], radius=0.5
        )
        self.assertEqual(result["classification"], "concurrent_map_update")

    def test_hit_after_crossing_is_not_a_preplan_obstacle(self):
        rows = self.baseline_rows(actual="KNOWN_FREE", raw="KNOWN_FREE")
        rows["map"] = [
            {"kind": "cell_transition", "position": [0.02, 0.0, 0.5],
             "phase": "hit", "from_type": "UNKNOWN", "to_type": "OCCUPIED",
             "stamp": 11.0},
        ]
        result = self.analyzer.classify_crossing(
            self.crossing(), rows["planner"], rows["commands"], rows["map"], radius=0.5
        )
        self.assertEqual(result["classification"], "obstacle_after_crossing")

    def test_missing_query_is_evidence_insufficient(self):
        rows = self.baseline_rows()
        rows["planner"] = [rows["planner"][0]]
        result = self.analyzer.classify_crossing(
            self.crossing(), rows["planner"], rows["commands"], rows["map"], radius=0.5
        )
        self.assertEqual(result["classification"], "planner_queries_missing")


if __name__ == "__main__":
    unittest.main()
