"""Tests for BaseTask behavior via MockTask."""

import json
from pathlib import Path

import pytest

from video2data.tests.mocks import MockData, MockTask
from video2data.common.base.base_task import BaseTask

# ── 可配置的输入输出路径 ──────────────────────────────────────────────────────
DEFAULT_INPUT_PATH = Path("/manifold-obs/world_model_data/self_built/UE/test/teat.json")


class TestParams:
    """Task parameter initialization."""

    def test_params_from_config(self):
        """Custom kwargs become params."""
        task = MockTask(num_workers=4, device="gpu", workers_per_gpu=2)
        assert task.params["device"] == "gpu"
        assert task.params["num_workers"] == 4
        assert task.params["workers_per_gpu"] == 2

    def test_default_params(self):
        """No kwargs → defaults."""
        task = MockTask()
        assert task.params["device"] == "cpu"
        assert task.params["num_workers"] == 1
        assert task.params["workers_per_gpu"] == 1


class TestBuildTask:
    """build_task() sets I/O paths."""

    def test_build_task_sets_paths(self):
        task = MockTask(input_path="/a/b.json", output_path="/c/d")
        assert isinstance(task.input_path, Path)
        assert isinstance(task.output_path, Path)
        assert str(task.input_path) == "/a/b.json"
        assert str(task.output_path) == "/c/d"


class TestProcessOnce:
    """Per-item processing modes."""

    def test_process_once_success(self, tmp_path):
        out = tmp_path / "out"
        task = MockTask(output_path=str(out), _saver_section="mock_info",
                        _process_mode="success")
        item = {"video_path": "/t/v.mp4", "video_id": "v", "id": 1}
        result = task.process_once(item)
        assert result == item

        # Bookkeeping in log/info/, delivery file clean with top-level is_valid.
        info = json.loads((out / "log" / "info" / "v.json").read_text())
        assert info["mock_info"]["mock"]["is_valid"] is True
        delivery = json.loads((out / "output" / "v.json").read_text())
        assert delivery["is_valid"] is True
        assert "mock_info" not in delivery

    def test_process_once_skip(self, tmp_path):
        task = MockTask(output_path=str(tmp_path / "out"), _process_mode="skip")
        result = task.process_once({"video_path": "/t/v.mp4", "video_id": "v", "id": 1})
        assert result is None

    def test_process_once_fail(self, tmp_path):
        task = MockTask(output_path=str(tmp_path / "out"), _process_mode="fail")
        with pytest.raises(RuntimeError):
            task.process_once({"video_path": "/t/v.mp4", "video_id": "v", "id": 1})


class TestRun:
    """End-to-end run() with multiprocessing."""

    def test_run_with_workers(self, tmp_path):
        # This checks worker orchestration, not access to a private legacy mount.
        items = MockData.items(100)
        for i, it in enumerate(items):
            it["video_id"] = f"real{i}"
        src = tmp_path / "src.json"
        MockData.write(items, src)
        task = MockTask(
            input_path=str(src),
            output_path=str(tmp_path / "out"),
            num_workers=4,
            device="cpu",
        )
        result = task.run()
        assert result == {"total": 100, "success": 100, "failed": 0, "skipped": 0}

    def test_run_empty_dataset(self, tmp_path):
        input_file = tmp_path / "input.json"
        MockData.write([], input_file)
        task = MockTask(
            input_path=str(input_file),
            output_path=str(tmp_path / "out"),
        )
        result = task.run()
        assert result == {"total": 0, "success": 0, "failed": 0, "skipped": 0}


class TestOverwriteParam:
    """`overwrite` flows from config into params."""

    def test_default_false(self):
        task = MockTask()
        assert task.params["overwrite"] is False

    def test_from_config(self):
        task = MockTask(overwrite=True)
        assert task.params["overwrite"] is True


class TestRunIO:
    """run() summary location + skip-gate counting, with isolated output dirs."""

    def test_summary_written_to_log_dir(self, tmp_path):
        items = MockData.items(3)
        input_file = tmp_path / "in.json"
        MockData.write(items, input_file)
        out = tmp_path / "out"

        task = MockTask(
            input_path=str(input_file), output_path=str(out),
            _saver_section="mock_info", num_workers=1, device="cpu",
        )
        result = task.run()

        summary = out / "log" / "summary" / "mock_summary.json"
        assert summary.exists()
        data = json.loads(summary.read_text())
        assert data["total"] == 3
        assert data["success"] == 3
        # no legacy results.json at top level
        assert not (out / "results.json").exists()

    def test_rerun_skips_already_processed(self, tmp_path):
        items = MockData.items(3)
        input_file = tmp_path / "in.json"
        MockData.write(items, input_file)
        out = tmp_path / "out"

        def _run():
            return MockTask(
                input_path=str(input_file), output_path=str(out),
                _saver_section="mock_info", num_workers=1, device="cpu",
            ).run()

        _run()  # first pass processes everything
        result = _run()  # second pass: all already recorded → skipped
        assert result["total"] == 3
        assert result["skipped"] == 3
        assert result["success"] == 0

    def test_overwrite_reprocesses(self, tmp_path):
        items = MockData.items(3)
        input_file = tmp_path / "in.json"
        MockData.write(items, input_file)
        out = tmp_path / "out"

        MockTask(
            input_path=str(input_file), output_path=str(out),
            _saver_section="mock_info", num_workers=1, device="cpu",
        ).run()
        result = MockTask(
            input_path=str(input_file), output_path=str(out),
            _saver_section="mock_info", num_workers=1, device="cpu",
            overwrite=True,
        ).run()
        assert result["skipped"] == 0
        assert result["success"] == 3

    def test_empty_dataset_writes_summary_to_log(self, tmp_path):
        input_file = tmp_path / "in.json"
        MockData.write([], input_file)
        out = tmp_path / "out"

        task = MockTask(
            input_path=str(input_file), output_path=str(out),
            _saver_section="mock_info",
        )
        result = task.run()
        assert result == {"total": 0, "success": 0, "failed": 0, "skipped": 0}
        assert (out / "log" / "summary" / "mock_summary.json").exists()
        assert not (out / "results.json").exists()


class _BareTask(BaseTask):
    def build_task(self): pass
    def process_once(self, item): return item


class TestRuntimeRequired:
    """runtime config block is required (no silent defaults)."""

    def test_runtime_block_required(self):
        with pytest.raises(ValueError):
            _BareTask(name="bare", config={})

    def test_runtime_missing_key_errors(self):
        with pytest.raises(ValueError):
            _BareTask(name="bare", config={"runtime": {"num_workers": 1, "device": "cpu"}})

    def test_runtime_block_accepted(self):
        t = _BareTask(name="bare", config={"runtime": dict(
            num_workers=3, device="cpu", workers_per_gpu=1, overwrite=True)})
        assert t.params["num_workers"] == 3 and t.params["overwrite"] is True

    def test_runtime_flat_rebuild_ok(self):
        t = _BareTask(name="bare", config=dict(
            num_workers=2, device="cpu", workers_per_gpu=1, overwrite=False))
        assert t.params["num_workers"] == 2


class TestTiming:
    """Task run duration is recorded in the summary and logged to file+terminal."""

    def test_summary_records_elapsed_and_logs_duration(self, tmp_path, caplog):
        items = MockData.items(3)
        input_file = tmp_path / "in.json"
        MockData.write(items, input_file)
        out = tmp_path / "out"

        task = MockTask(
            input_path=str(input_file), output_path=str(out),
            _saver_section="mock_info", num_workers=1, device="cpu",
        )
        with caplog.at_level(25):  # DONE level
            result = task.run()

        # Return value stays counts-only (no elapsed leak that would break
        # the exact-equality assertions elsewhere).
        assert "elapsed_seconds" not in result

        summary = json.loads((out / "log" / "summary" / "mock_summary.json").read_text())
        assert summary["total"] == 3 and summary["success"] == 3
        assert isinstance(summary["elapsed_seconds"], (int, float))
        assert summary["elapsed_seconds"] >= 0

        # Completion is logged with the duration (reaches both console + file handlers).
        assert any("completed in" in r.getMessage() for r in caplog.records)

    def test_empty_dataset_summary_records_elapsed(self, tmp_path):
        input_file = tmp_path / "in.json"
        MockData.write([], input_file)
        out = tmp_path / "out"

        task = MockTask(
            input_path=str(input_file), output_path=str(out),
            _saver_section="mock_info",
        )
        result = task.run()
        assert "elapsed_seconds" not in result
        summary = json.loads((out / "log" / "summary" / "mock_summary.json").read_text())
        assert isinstance(summary["elapsed_seconds"], (int, float))
        assert summary["elapsed_seconds"] >= 0

    def test_summary_records_task_type(self, tmp_path):
        items = MockData.items(2)
        input_file = tmp_path / "in.json"
        MockData.write(items, input_file)
        out = tmp_path / "out"
        task = MockTask(input_path=str(input_file), output_path=str(out),
                        _saver_section="mock_info", num_workers=1, device="cpu")
        task.run()
        summary = json.loads((out / "log" / "summary" / "mock_summary.json").read_text())
        assert summary["task_type"] == "MockTask"


class TestSegmentHelpers:
    """Shared segment planning/reuse helpers on BaseTask (via MockTask)."""

    def _task(self, tmp_path):
        return MockTask(output_path=str(tmp_path / "out"),
                        _saver_section="annotation_info", _task_name="caption_locomotion")

    def _write_info(self, out, key, section):
        d = out / "log" / "info"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{key}.json").write_text(json.dumps(
            {"annotation_info": {"caption_locomotion": section}}))

    def test_prior_task_info_reads_own_section(self, tmp_path):
        out = tmp_path / "out"
        task = self._task(tmp_path)
        self._write_info(out, "v", {"is_valid": False, "segments": [{"segment_id": "c0"}]})
        item = {"video_id": "v", "video_path": "/x/v.mp4"}
        assert task.prior_task_info(item)["segments"] == [{"segment_id": "c0"}]

    def test_prior_task_info_absent(self, tmp_path):
        task = self._task(tmp_path)
        assert task.prior_task_info({"video_id": "nope", "video_path": "/x/n.mp4"}) == {}

    def test_plan_segments_precedence(self, tmp_path):
        out = tmp_path / "out"
        task = self._task(tmp_path)
        self._write_info(out, "v", {"is_valid": False, "segments": [
            {"segment_id": "c_fail", "is_valid": False},
            {"segment_id": "c_ok", "is_valid": True},
        ]})
        item = {"video_id": "v", "video_path": "/x/v.mp4", "segments": [
            {"segment_id": "c_fail", "is_valid": True},
            {"segment_id": "c_ok", "is_valid": True},
            {"segment_id": "c_upstream", "is_valid": False},
            {"segment_id": "c_new", "is_valid": True},
        ]}
        plan = task.plan_segments(item)
        assert [(p["segment"]["segment_id"], p["action"]) for p in plan] == [
            ("c_fail", "rerun"), ("c_ok", "reuse"),
            ("c_upstream", "skip"), ("c_new", "first")]

    def test_plan_segments_no_prior_all_first_or_skip(self, tmp_path):
        task = self._task(tmp_path)
        item = {"video_id": "fresh", "video_path": "/x/f.mp4", "segments": [
            {"segment_id": "c0", "is_valid": True},
            {"segment_id": "c1", "is_valid": False},
        ]}
        plan = task.plan_segments(item)
        assert [(p["segment"]["segment_id"], p["action"]) for p in plan] == [
            ("c0", "first"), ("c1", "skip")]

    def test_plan_segments_overwrite_ignores_prior(self, tmp_path):
        out = tmp_path / "out"
        task = MockTask(output_path=str(out), _saver_section="annotation_info",
                        _task_name="caption_locomotion", overwrite=True)
        self._write_info(out, "v", {"is_valid": True, "segments": [
            {"segment_id": "c0", "is_valid": True}]})
        item = {"video_id": "v", "video_path": "/x/v.mp4", "segments": [
            {"segment_id": "c0", "is_valid": True},
            {"segment_id": "c1", "is_valid": False}]}
        plan = task.plan_segments(item)
        # overwrite ⇒ prior reuse ignored (full recompute) but upstream skip kept.
        assert [(p["segment"]["segment_id"], p["action"]) for p in plan] == [
            ("c0", "first"), ("c1", "skip")]

    def test_reuse_prior_segment(self, tmp_path):
        task = self._task(tmp_path)
        item = {"video_id": "v", "caption_locomotion": {"segments": [
            {"segment_id": "c0", "comprehensive_narrative": "old"}]}}
        assert task.reuse_prior_segment(item, "caption_locomotion", "c0")[
            "comprehensive_narrative"] == "old"
        assert task.reuse_prior_segment(item, "caption_locomotion", "missing") == {}
