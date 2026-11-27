"""Tests for wam BaseWorkflow lifecycle."""

from pathlib import Path
from typing import Any

from wam_pipeline.core.base_workflow import BaseWorkflow


class _WF(BaseWorkflow):
    def run_tasks(self, *a: Any, **k: Any) -> str:
        return "ran"


class TestLifecycle:
    def test_prepare_output_creates_skeleton(self, tmp_path: Path):
        cfg = {"name": "wf", "data": {"input_path": "x", "output_path": str(tmp_path / "out")}}
        wf = _WF(name="wf", config=cfg)
        wf.prepare_output()
        out = tmp_path / "out"
        # delivery dirs mirror the source tree and are created per-episode, so
        # there is no shared "output/" root in the skeleton anymore.
        assert not (out / "output").exists()
        assert (out / "config").is_dir()
        assert (out / "log" / "info").is_dir()
        assert (out / "log" / "summary").is_dir()
        assert (out / "temp").is_dir()

    def test_run_calls_run_tasks_then_cleans_temp(self, tmp_path: Path):
        cfg = {"name": "wf", "data": {"input_path": "x", "output_path": str(tmp_path / "out")}}
        wf = _WF(name="wf", config=cfg)
        assert wf.run() == "ran"
        assert not (tmp_path / "out" / "temp").exists()

    def test_output_dir_none_without_config(self):
        wf = _WF(name="wf", config=None)
        assert wf.output_dir is None
        # prepare_output is a no-op (must not raise)
        wf.prepare_output()

    def test_add_task_appends(self, tmp_path: Path):
        wf = _WF(name="wf", config=None)
        wf.add_task(object())
        assert len(wf.tasks) == 1
