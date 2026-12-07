"""Tests for BaseWorkflow behavior using MockWorkflow + MockTask.

All tests use real multiprocessing (spawn). No FakeProcess needed because
MockTask inlines behavior attrs into ``self.params``.
"""

import json
from pathlib import Path

from video2data.tests.mocks import MockData, MockWorkflow
from video2data.common import DataLoader

# ── 可配置的输入输出路径 ──────────────────────────────────────────────────────
DEFAULT_INPUT_PATH = Path("/manifold-obs/world_model_data/self_built/UE/test/teat.json")


def _real_source_with_video_id(dst: Path) -> list[dict]:
    """Isolated 100-row fixture; MockTask never decodes these synthetic paths."""
    items = MockData.items(100)
    for i, it in enumerate(items):
        it["video_id"] = f"real{i}"
    MockData.write(items, dst)
    return items


class TestBaseWorkflow:
    """Exercises BaseWorkflow via MockWorkflow + MockTask."""

    def test_builds_tasks_from_config(self, workflow_config):
        """MockWorkflow with config containing 3 tasks creates 3 MockTasks."""
        workflow = MockWorkflow(config=workflow_config)
        workflow.build_workflow()
        assert len(workflow.tasks) == 3
        names = [t.name for t in workflow.tasks]
        assert "acquisition" in names
        assert "quality_check" in names
        assert "features" in names

    def test_params_propagate_to_tasks(self):
        """Config params like num_workers / device propagate into task.params."""
        config = MockData.workflow_config(
            tasks={"my_task": {"num_workers": 8, "device": "cpu"}},
        )
        workflow = MockWorkflow(config=config)
        workflow.build_workflow()
        assert len(workflow.tasks) == 1
        task = workflow.tasks[0]
        assert task.params["num_workers"] == 8
        assert task.params["device"] == "cpu"

    def test_all_tasks_succeed(self, tmp_path):
        """3 tasks processing 100 real items all report success=100."""
        output_dir = tmp_path / "out"
        src = tmp_path / "src.json"
        _real_source_with_video_id(src)
        config = MockData.workflow_config(
            input_path=str(src),
            output_path=str(output_dir),
            tasks={
                "acq": {"num_workers": 2, "device": "cpu"},
                "qc": {"num_workers": 2, "device": "cpu"},
                "feat": {"num_workers": 2, "device": "cpu"},
            },
        )
        workflow = MockWorkflow(config=config)
        workflow.build_workflow()
        results = workflow.run()

        assert len(results) == 3
        for result in results:
            assert result["success"] == 100
            assert result["total"] == 100
            assert result["failed"] == 0

    def test_section_output_accumulation(self, tmp_path):
        """2 tasks with _saver_section nest bookkeeping under section -> task_name."""
        output_dir = tmp_path / "out"
        src = tmp_path / "src.json"
        _real_source_with_video_id(src)
        config = MockData.workflow_config(
            input_path=str(src),
            output_path=str(output_dir),
            tasks={
                "task_a": {"num_workers": 1, "device": "cpu"},
                "task_b": {"num_workers": 1, "device": "cpu"},
            },
        )
        workflow = MockWorkflow(config=config)
        workflow.build_workflow()
        workflow.run()

        # Bookkeeping accumulates in log/info/<stem>.json
        info_files = sorted((output_dir / "log" / "info").glob("*.json"))
        assert len(info_files) > 0
        data = json.loads(info_files[0].read_text())

        # Verify section nesting for task_a
        assert "task_a_info" in data
        assert "task_a" in data["task_a_info"]
        assert data["task_a_info"]["task_a"]["is_valid"] is True
        assert data["task_a_info"]["task_a"]["processed"] is True

        # Verify section nesting for task_b
        assert "task_b_info" in data
        assert "task_b" in data["task_b_info"]
        assert data["task_b_info"]["task_b"]["is_valid"] is True
        assert data["task_b_info"]["task_b"]["processed"] is True

        # Delivery file stays clean (no info sections).
        delivery = json.loads((output_dir / "output" / info_files[0].name).read_text())
        assert "task_a_info" not in delivery
        assert "task_b_info" not in delivery

    def test_with_fail_markers(self, tmp_path):
        """Items with _fail_on='acq' cause acq is_valid=False; downstream sections still accumulate."""
        # Create 5 items: 2 marked to fail on "acq", 3 normal
        items = MockData.items_with_markers([
            {"_fail_on": "acq"},
            {"_fail_on": "acq"},
            {},
            {},
            {},
        ])
        input_file = tmp_path / "input.json"
        MockData.write(items, input_file)

        output_dir = tmp_path / "out"
        config = MockData.workflow_config(
            input_path=str(input_file),
            output_path=str(output_dir),
            tasks={
                "acq": {"num_workers": 1, "device": "cpu"},
                "qc": {"num_workers": 1, "device": "cpu"},
            },
        )
        workflow = MockWorkflow(config=config)
        workflow.build_workflow()
        results = workflow.run()

        assert len(results) == 2
        # acq: 5 total, 3 success (items 2-4), 2 skipped (items 0-1)
        assert results[0]["total"] == 5
        assert results[0]["success"] == 3
        assert results[0]["skipped"] == 2
        # qc: all 5 succeed
        assert results[1]["total"] == 5
        assert results[1]["success"] == 5

        # Fail-marked item — acq is invalid, qc still accumulates (in log/info/)
        info = json.loads((output_dir / "log" / "info" / "vid0.json").read_text())
        assert info["acq_info"]["acq"]["is_valid"] is False
        assert info["acq_info"]["acq"]["processed"] is False
        assert info["qc_info"]["qc"]["is_valid"] is True

        # Normal item — both tasks succeed
        info2 = json.loads((output_dir / "log" / "info" / "vid2.json").read_text())
        assert info2["acq_info"]["acq"]["is_valid"] is True
        assert info2["qc_info"]["qc"]["is_valid"] is True

    def test_empty_workflow_config(self):
        """Empty config or empty tasks dict doesn't crash; tasks list is empty or handled gracefully."""
        # Case 1: config={} — falsy dict, build_workflow returns early
        workflow = MockWorkflow(config={})
        workflow.build_workflow()
        assert len(workflow.tasks) == 0
        results = workflow.run()
        assert len(results) == 0

        # Case 2: config with empty tasks dict
        config = {
            "name": "test",
            "data": {
                "input_path": "/tmp/dummy.json",
                "output_path": "/tmp/dummy_out",
            },
            "tasks": {},
        }
        workflow2 = MockWorkflow(config=config)
        workflow2.build_workflow()
        assert len(workflow2.tasks) == 0
        results2 = workflow2.run()
        assert len(results2) == 0


class TestOrchestration:
    """BaseWorkflow.run() owns the output-dir lifecycle."""

    def _config(self, tmp_path: Path) -> dict:
        src = tmp_path / "src.json"
        _real_source_with_video_id(src)
        return MockData.workflow_config(
            input_path=str(src),
            output_path=str(tmp_path / "out"),
            tasks={"acq": {"num_workers": 1, "device": "cpu"}},
        )

    def test_creates_log_and_temp_dirs(self, tmp_path):
        out = tmp_path / "out"
        workflow = MockWorkflow(config=self._config(tmp_path))
        workflow.build_workflow()
        workflow.run()
        assert (out / "log").is_dir()

    def test_temp_removed_after_run(self, tmp_path):
        out = tmp_path / "out"
        workflow = MockWorkflow(config=self._config(tmp_path))
        workflow.build_workflow()

        # A task drops an intermediate file in temp/ during the run; it should
        # be gone once the workflow finishes.
        original = workflow.run_tasks

        def _run_tasks(*a, **k):
            (out / "temp").mkdir(parents=True, exist_ok=True)
            (out / "temp" / "scratch.bin").write_text("x")
            return original(*a, **k)

        workflow.run_tasks = _run_tasks
        workflow.run()
        assert not (out / "temp").exists()

    def test_copies_config_py_snapshot(self, tmp_path):
        config_py = tmp_path / "my_config.py"
        config_py.write_text("workflow = dict(name='x')\n")
        out = tmp_path / "out"

        workflow = MockWorkflow(
            config=self._config(tmp_path), config_path=str(config_py)
        )
        workflow.build_workflow()
        workflow.run()

        # Snapshot lands in config/ tagged with the run timestamp.
        snapshots = list((out / "config").glob("config_*.py"))
        assert len(snapshots) == 1
        assert snapshots[0].read_text() == "workflow = dict(name='x')\n"

    def test_missing_config_path_does_not_crash(self, tmp_path):
        out = tmp_path / "out"
        workflow = MockWorkflow(config=self._config(tmp_path), config_path=None)
        workflow.build_workflow()
        workflow.run()  # no config snapshot, but no crash
        assert list((out / "config").glob("config_*.py")) == []

    def test_run_returns_run_tasks_result(self, tmp_path):
        workflow = MockWorkflow(config=self._config(tmp_path))
        workflow.build_workflow()
        results = workflow.run()
        assert len(results) == 1
        assert results[0]["total"] == 100
