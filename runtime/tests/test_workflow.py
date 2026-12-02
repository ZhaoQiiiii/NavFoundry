"""Tests for Stage1Workflow.

Uses monkeypatch on FormatConvertTask.can_read_video to avoid real video I/O.
Real multiprocessing works because fork start method enables class-level
monkeypatch propagation to child processes.
"""

import json
import multiprocessing as mp
from pathlib import Path

import pytest

from common import DataLoader
from wm_pipeline.workflows.wm_workflow import Stage1Workflow, load_config

# ── 可配置的输入输出路径 ──────────────────────────────────────────────────────
DEFAULT_INPUT_PATH = Path("/manifold-obs/world_model_data/self_built/UE/test/teat.json")

# Ensure fork start method so class-level monkeypatch propagates to
# forked child processes.  The production code tries to set "spawn" but
# accepts RuntimeError — with fork already active that attempt fails
# silently and we keep fork.
try:
    mp.set_start_method("fork", force=True)
except RuntimeError:
    pass


def _make_config(input_path: str, output_path: str) -> dict:
    return {
        "name": "test",
        "data": {"input_path": input_path, "output_path": output_path},
        "tasks": {"format_convert": {"type": "FormatConvertTask", "runtime": {
            "num_workers": 1, "device": "cpu", "workers_per_gpu": 1, "overwrite": False}}},
    }


def _real_source_with_video_id(dst: Path) -> list[dict]:
    """Write a temp source from the real data with a synthetic video_id per item.

    teat.json predates the md5 contract; the operator now keys every artifact by
    the required video_id, so we stamp a stable one per item.
    """
    from tests.mocks import MockData

    items = DataLoader(DEFAULT_INPUT_PATH).fetch_all()
    for i, it in enumerate(items):
        it["video_id"] = f"real{i}"
    MockData.write(items, dst)
    return items


_CAN_READ_VIDEO = "wm_pipeline.tasks.acquisition.task_format_convert.FormatConvertTask.can_read_video"


def test_workflow_runs_with_real_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """100 real items with monkeypatched can_read_video → 100 valid outputs."""
    monkeypatch.setattr(_CAN_READ_VIDEO, lambda self, path: True)

    output_path = tmp_path / "out"
    src = tmp_path / "src.json"
    items = _real_source_with_video_id(src)
    config = _make_config(str(src), str(output_path))

    workflow = Stage1Workflow(config=config)
    workflow.build_workflow()
    workflow.run()

    assert len(items) == 100
    for item in items:
        key = item["video_id"]
        # Delivery file: clean, top-level is_valid.
        delivery = output_path / "output" / f"{key}.json"
        assert delivery.exists(), f"Missing delivery: {delivery}"
        ddata = json.loads(delivery.read_text())
        assert ddata["is_valid"] is True
        assert "acquisition_info" not in ddata
        # Bookkeeping file in log/info/.
        info = output_path / "log" / "info" / f"{key}.json"
        assert info.exists(), f"Missing info: {info}"
        acq = json.loads(info.read_text())["acquisition_info"]["format_convert"]
        assert acq["is_valid"] is True
        assert acq["format_convert"] is True


def test_workflow_with_bad_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """can_read_video=False → delivery is_valid=False, info format_convert=True."""
    monkeypatch.setattr(_CAN_READ_VIDEO, lambda self, path: False)

    output_path = tmp_path / "out"
    src = tmp_path / "src.json"
    items = _real_source_with_video_id(src)
    config = _make_config(str(src), str(output_path))

    workflow = Stage1Workflow(config=config)
    workflow.build_workflow()
    workflow.run()

    assert len(items) == 100
    for item in items:
        key = item["video_id"]
        delivery = json.loads((output_path / "output" / f"{key}.json").read_text())
        assert delivery["is_valid"] is False
        acq = json.loads((output_path / "log" / "info" / f"{key}.json").read_text())
        acq = acq["acquisition_info"]["format_convert"]
        assert acq["is_valid"] is False
        assert acq["format_convert"] is True


def test_workflow_empty_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty input → no per-video files; only the task summary under log/."""
    from tests.mocks import MockData

    monkeypatch.setattr(_CAN_READ_VIDEO, lambda self, path: True)

    input_path = tmp_path / "input.json"
    MockData.write([], input_path)

    output_path = tmp_path / "out"
    config = _make_config(str(input_path), str(output_path))

    workflow = Stage1Workflow(config=config)
    workflow.build_workflow()
    workflow.run()

    # No delivery files under output/.
    assert sorted((output_path / "output").glob("*.json")) == []
    # Summary written under log/summary/.
    assert (output_path / "log" / "summary" / "format_convert_summary.json").exists()
    # temp/ cleaned up.
    assert not (output_path / "temp").exists()


def test_load_config_returns_path() -> None:
    """load_config returns (config, config_path); default uses the module file."""
    config, config_path = load_config(None)
    assert config["name"] == "wm_workflow"
    assert config_path is not None
    assert config_path.endswith("wm_config.py")


def test_workflow_name_from_config() -> None:
    """Stage1Workflow takes its name from config["name"] (drives the log file name)."""
    wf = Stage1Workflow(config={"name": "segmentation_workflow", "data": {}, "tasks": {}})
    assert wf.name == "segmentation_workflow"


def test_workflow_name_default() -> None:
    """Missing config name falls back to the default workflow name."""
    wf = Stage1Workflow(config={"data": {}, "tasks": {}})
    assert wf.name == "stage1_workflow"


def test_build_workflow_requires_task_type(tmp_path: Path) -> None:
    """A task entry without 'type' is rejected at build time."""
    config = {
        "name": "t",
        "data": {"input_path": str(tmp_path / "in.json"), "output_path": str(tmp_path / "out")},
        "tasks": {"format_convert": {"runtime": {
            "num_workers": 1, "device": "cpu", "workers_per_gpu": 1, "overwrite": False}}},
    }
    wf = Stage1Workflow(config=config)
    with pytest.raises(ValueError, match="type"):
        wf.build_workflow()


def test_build_workflow_rejects_unknown_type(tmp_path: Path) -> None:
    """An unknown operator class name is rejected at build time."""
    config = {
        "name": "t",
        "data": {"input_path": str(tmp_path / "in.json"), "output_path": str(tmp_path / "out")},
        "tasks": {"x": {"type": "NoSuchTask", "runtime": {
            "num_workers": 1, "device": "cpu", "workers_per_gpu": 1, "overwrite": False}}},
    }
    wf = Stage1Workflow(config=config)
    with pytest.raises(ValueError, match="Unknown task type"):
        wf.build_workflow()


