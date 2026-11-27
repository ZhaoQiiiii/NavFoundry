"""Tests for wam BaseTask behavior via MockTask."""

import json

import pytest

from tests.wam.mocks import MockData, MockTask
from wam_pipeline.core.base_task import BaseTask


class TestRuntimeRequired:
    def test_runtime_block_required(self):
        class _Bare(BaseTask):
            def build_task(self): pass
            def process_once(self, item): return item
        with pytest.raises(ValueError):
            _Bare(name="bare", config={})


class TestProcessOnce:
    def test_success_writes_delivery_and_info(self, tmp_path):
        out = tmp_path / "out"
        task = MockTask(output_path=str(out), _saver_section="mock_info")
        item = {"episode_id": "ep0", "id": 1, "tags": [],
                "episode_link": "tos://manifold-obs/task/sess/episode_0"}
        assert task.process_once(item) == item
        info = json.loads((out / "log" / "info" / "ep0.json").read_text())
        assert info["mock_info"]["mock"]["is_valid"] is True
        delivery = json.loads((out / "task" / "sess" / "episode_0" / "episode.json").read_text())
        assert delivery["is_valid"] is True
        assert "mock_info" not in delivery


class TestRunIO:
    def test_run_processes_qc_passed(self, tmp_path):
        items = MockData.items(3)
        input_file = tmp_path / "in.json"
        MockData.write(items, input_file)
        out = tmp_path / "out"
        task = MockTask(input_path=str(input_file), output_path=str(out),
                        _saver_section="mock_info", num_workers=1, device="cpu")
        result = task.run()
        assert result == {"total": 3, "success": 3, "failed": 0, "skipped": 0}
        summary = json.loads((out / "log" / "summary" / "mock_summary.json").read_text())
        assert summary["task_type"] == "MockTask"

    def test_run_skips_qc_failed(self, tmp_path):
        items = MockData.items(2, qc_pass=False)
        input_file = tmp_path / "in.json"
        MockData.write(items, input_file)
        out = tmp_path / "out"
        task = MockTask(input_path=str(input_file), output_path=str(out),
                        _saver_section="mock_info", num_workers=1, device="cpu")
        result = task.run()
        assert result["total"] == 2
        assert result["skipped"] == 2
        assert result["success"] == 0

    def test_rerun_skips_already_processed(self, tmp_path):
        items = MockData.items(3)
        input_file = tmp_path / "in.json"
        MockData.write(items, input_file)
        out = tmp_path / "out"

        def _run():
            return MockTask(input_path=str(input_file), output_path=str(out),
                            _saver_section="mock_info", num_workers=1, device="cpu").run()
        _run()
        result = _run()
        assert result["skipped"] == 3
        assert result["success"] == 0

    def test_run_merges_multiple_inputs(self, tmp_path):
        # two input files, one overlapping episode_id → merged + deduped
        f1 = MockData.write(MockData.items(2), tmp_path / "a.json")           # ep0, ep1
        f2 = MockData.write(MockData.items(3), tmp_path / "b.json")           # ep0, ep1, ep2
        out = tmp_path / "out"
        task = MockTask(input_path=[str(f1), str(f2)], output_path=str(out),
                        _saver_section="mock_info", num_workers=1, device="cpu")
        result = task.run()
        # 5 items read, 1 duplicate dropped → 3 unique processed, single output dir
        assert result["total"] == 3
        assert result["success"] == 3


class TestSegmentHelpers:
    def _task(self, tmp_path):
        return MockTask(output_path=str(tmp_path / "out"),
                        _saver_section="annotation_info", _task_name="caption_manipulation")

    def _write_info(self, out, key, section):
        d = out / "log" / "info"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{key}.json").write_text(json.dumps(
            {"annotation_info": {"caption_manipulation": section}}))

    def test_plan_segments_precedence(self, tmp_path):
        out = tmp_path / "out"
        task = self._task(tmp_path)
        self._write_info(out, "ep0", {"is_valid": False, "segments": [
            {"segment_id": "c_fail", "is_valid": False},
            {"segment_id": "c_ok", "is_valid": True},
        ]})
        item = {"episode_id": "ep0", "segments": [
            {"segment_id": "c_fail", "is_valid": True},
            {"segment_id": "c_ok", "is_valid": True},
            {"segment_id": "c_upstream", "is_valid": False},
            {"segment_id": "c_new", "is_valid": True},
        ]}
        plan = task.plan_segments(item)
        assert [(p["segment"]["segment_id"], p["action"]) for p in plan] == [
            ("c_fail", "rerun"), ("c_ok", "reuse"),
            ("c_upstream", "skip"), ("c_new", "first")]

    def test_reuse_prior_segment(self, tmp_path):
        task = self._task(tmp_path)
        item = {"episode_id": "ep0", "caption_manipulation": {"segments": [
            {"segment_id": "c0", "subtask_text": "old"}]}}
        assert task.reuse_prior_segment(item, "caption_manipulation", "c0")["subtask_text"] == "old"
        assert task.reuse_prior_segment(item, "caption_manipulation", "missing") == {}
