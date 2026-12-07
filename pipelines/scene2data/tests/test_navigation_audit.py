"""导航实验 trial/组级只读对账。"""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT = REPO_ROOT / "pipelines/scene2data/tools/navigation_eval/audit_trials.py"


def load_audit_module():
    spec = importlib.util.spec_from_file_location("audit_trials_under_test", AUDIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def event(kind, stamp, target_index=1, adjusted=False):
    return {
        "schema": "zero-foundry/navigation-event-v1",
        "run_id": "run",
        "target_index": target_index,
        "event": kind,
        "requested": {"x": 2.0, "y": 0.0, "z": 0.0},
        "adjusted": {"x": 2.1, "y": 0.0, "z": 0.0} if adjusted else None,
        "details": {"adjusted": adjusted},
        "stamp": stamp,
    }


def write_run(
    candidate_dir,
    run_name,
    repeat_id,
    group_id,
    cycle=1,
    events=None,
    exit_code=0,
    status="complete",
    odom_rows=2,
):
    run = candidate_dir / "runs" / run_name
    run.mkdir(parents=True)
    with (run / "events.jsonl").open("w", encoding="utf-8") as handle:
        for item in events or []:
            handle.write(json.dumps(item) + "\n")
    with (run / "odom.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["recv_time", "stamp", "x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz"]
        )
        for index in range(odom_rows):
            writer.writerow([1000.0 + index * 0.1, 1000.0 + index * 0.1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0])
    (run / "collection.json").write_text(
        json.dumps(
            {
                "schema": "zero-foundry/collection-run-v1",
                "run_id": run_name,
                "attempt_id": repeat_id,
                "scene_name": "scene",
                "scene_key": "scene",
                "group_id": group_id,
                "cycle": cycle,
                "exit_code": exit_code,
                "status": status,
            }
        ),
        encoding="utf-8",
    )
    return run


def write_plan(candidate_dir, groups):
    candidate_dir.mkdir(parents=True, exist_ok=True)
    (candidate_dir / "plan.json").write_text(
        json.dumps(
            {
                "schema": "zero-foundry/scene-plan-v1",
                "scene_name": "scene",
                "discrete": True,
                "groups": groups,
            }
        ),
        encoding="utf-8",
    )


def write_group_result(candidate_dir, repeat_id, group_id, status="complete", reason=""):
    directory = candidate_dir / "group_results"
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "zero-foundry/group-result-v1",
        "attempt_id": repeat_id,
        "group_id": str(group_id),
        "status": status,
        "reason": reason,
    }
    (directory / f"{repeat_id}_group_{group_id}.json").write_text(json.dumps(payload), encoding="utf-8")


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.experiment = self.root / "experiment"
        self.candidate = self.experiment / "final"
        write_plan(
            self.candidate,
            [
                {"group_id": "1", "targets_in_group": 1, "expected_samples": 1},
                {"group_id": "2", "targets_in_group": 2, "expected_samples": 2},
                {"group_id": "3", "targets_in_group": 1, "expected_samples": 1},
                {"group_id": "4", "targets_in_group": 1, "expected_samples": 1},
            ],
        )
        (self.experiment / "experiment.json").write_text(
            json.dumps({"experiment_id": "fixture", "repeats": 2}), encoding="utf-8"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def audit(self):
        module = load_audit_module()
        return module.audit_experiment(self.experiment, self.root / "audit")

    def rows_for(self, result, **criteria):
        return [
            row
            for row in result["trials"]
            if all(str(row.get(key)) == str(value) for key, value in criteria.items())
        ]

    def test_two_repeats_with_cycle_one_keep_distinct_identities(self):
        for repeat_id in ("r1", "r2"):
            write_run(
                self.candidate,
                f"{repeat_id}_g1_c1",
                repeat_id,
                "1",
                events=[event("goal_published", 1.0), event("reached", 2.0)],
            )
        result = self.audit()
        rows = self.rows_for(result, candidate="final", group_id="1", target_index=1)
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["repeat_id"] for row in rows}, {"r1", "r2"})
        self.assertEqual(len({(row["repeat_id"], row["run_id"], row["cycle"]) for row in rows}), 2)

    def test_multi_target_group_and_retry_cycles_link_to_one_group(self):
        write_run(
            self.candidate,
            "r1_g2_c1",
            "r1",
            "2",
            events=[
                event("goal_published", 1.0, target_index=1),
                event("reached", 2.0, target_index=1),
                event("goal_published", 3.0, target_index=2),
                event("reached", 4.0, target_index=2),
            ],
        )
        write_run(
            self.candidate,
            "r1_g2_c2",
            "r1",
            "2",
            cycle=2,
            events=[event("goal_published", 5.0, target_index=2), event("reached", 6.0, target_index=2)],
        )
        result = self.audit()
        rows = self.rows_for(result, candidate="final", repeat_id="r1", group_id="2")
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["target_index"] for row in rows}, {1, 2})
        self.assertEqual({row["cycle"] for row in rows}, {1, 2})
        groups = [
            row for row in result["groups"] if row["group_id"] == "2" and row["repeat_id"] == "r1"
        ]
        self.assertEqual(len(groups), 1)
        self.assertEqual(int(groups[0]["observed_trial_count"]), 3)
        self.assertEqual(int(groups[0]["frozen_trial_count"]), 2)

    def test_missing_reached_event_is_not_filled_by_complete_collection(self):
        write_run(
            self.candidate,
            "r1_g3_c1",
            "r1",
            "3",
            events=[event("goal_published", 1.0)],
        )
        result = self.audit()
        rows = self.rows_for(result, candidate="final", repeat_id="r1", group_id="3")
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["reached_event"])
        self.assertEqual(rows[0]["event_result"], "missing_data")
        self.assertEqual(rows[0]["collection_status"], "complete")

    def test_reached_trial_and_timeout_group_keep_both_facts(self):
        write_run(
            self.candidate,
            "r1_g4_c1",
            "r1",
            "4",
            events=[event("goal_published", 1.0), event("reached", 2.0)],
        )
        write_group_result(self.candidate, "r1", "4", status="timeout", reason="group budget")
        result = self.audit()
        row = self.rows_for(result, candidate="final", repeat_id="r1", group_id="4")[0]
        self.assertEqual(row["event_result"], "reached_requested")
        group = [item for item in result["groups"] if item["group_id"] == "4"][0]
        self.assertEqual(group["archive_status"], "timeout")
        self.assertEqual(group["event_reached_count"], 1)
        self.assertTrue(group["status_conflict"])

    def test_missing_frozen_target_is_explicitly_indexed(self):
        write_run(
            self.candidate,
            "r1_g1_c1",
            "r1",
            "1",
            events=[event("goal_published", 1.0), event("reached", 2.0)],
        )
        result = self.audit()
        rows = self.rows_for(result, candidate="final", repeat_id="r1", group_id="2")
        self.assertEqual({row["target_index"] for row in rows}, {1, 2})
        self.assertTrue(all(not row["observed"] for row in rows))
        self.assertTrue(all(row["event_result"] == "missing_data" for row in rows))

    def test_input_manifest_records_raw_file_digests(self):
        run_dir = write_run(
            self.candidate,
            "r1_g1_c1",
            "r1",
            "1",
            events=[event("goal_published", 1.0), event("reached", 2.0)],
        )
        result = self.audit()
        manifest = result["manifest"]
        paths = {entry["path"] for entry in manifest["files"]}
        self.assertIn(str(self.candidate / "plan.json"), paths)
        self.assertIn(str(run_dir / "collection.json"), paths)
        self.assertIn(str(run_dir / "events.jsonl"), paths)
        self.assertTrue(all(len(entry["sha256"]) == 64 for entry in manifest["files"]))


if __name__ == "__main__":
    unittest.main()
