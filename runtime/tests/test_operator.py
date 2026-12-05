"""Tests for FormatConvertTask operator."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.mocks import MockData
from wm_pipeline.tasks.acquisition.task_format_convert import FormatConvertTask

# ── 可配置的输入输出路径 ──────────────────────────────────────────────────────
DEFAULT_INPUT_PATH = Path("/manifold-obs/world_model_data/self_built/UE/test/teat.json")

_RUNTIME = dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False)

# ---------------------------------------------------------------------------
# Fake VideoCapture helpers
# ---------------------------------------------------------------------------


class FakeVideoCapture:
    """Mock for cv2.VideoCapture that simulates a readable video."""

    def __init__(self, path_str: str) -> None:
        self._path = path_str
        self._call_count = 0

    def isOpened(self) -> bool:
        return True

    def read(self):
        self._call_count += 1
        if self._call_count <= 3:
            return (True, np.zeros((100, 100, 3), dtype=np.uint8))
        return (False, None)

    def release(self) -> None:
        pass


class FakeVideoCaptureNotOpened(FakeVideoCapture):
    """Mock for cv2.VideoCapture that simulates an unopenable video."""

    def isOpened(self) -> bool:
        return False


# ===================================================================
# Tests
# ===================================================================


def test_missing_video_path(tmp_path: Path) -> None:
    """Item without video_path -> process_once returns None, is_valid=False."""
    out = tmp_path / "out"
    task = FormatConvertTask(input_path=DEFAULT_INPUT_PATH, output_path=out, runtime=_RUNTIME)
    item = {"id": 1, "video_id": "item1"}  # no "video_path" key
    result = task.process_once(item)
    assert result is None

    info = out / "log" / "info" / "item1.json"
    assert info.exists()
    data = json.loads(info.read_text())
    assert data["acquisition_info"]["format_convert"]["is_valid"] is False

    # Delivery file stays clean: no info section, top-level is_valid only.
    delivery = json.loads((out / "output" / "item1.json").read_text())
    assert delivery["is_valid"] is False
    assert "acquisition_info" not in delivery


def test_can_read_video_success(tmp_path: Path, monkeypatch) -> None:
    """Openable video -> can_read_video returns True."""
    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCapture)

    video_file = tmp_path / "good.mp4"
    video_file.write_text("dummy")  # makes .exists() / .is_file() return True

    out = tmp_path / "out"
    task = FormatConvertTask(input_path=DEFAULT_INPUT_PATH, output_path=out, runtime=_RUNTIME)
    item = {"video_path": str(video_file), "video_id": "good", "id": 10}
    result = task.process_once(item)
    assert result == item

    info = json.loads((out / "log" / "info" / "good.json").read_text())
    assert info["acquisition_info"]["format_convert"]["is_valid"] is True

    delivery = json.loads((out / "output" / "good.json").read_text())
    assert delivery["is_valid"] is True


def test_can_read_video_failure(tmp_path: Path, monkeypatch) -> None:
    """Unopenable video -> can_read_video returns False."""
    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCaptureNotOpened)

    video_file = tmp_path / "bad.mp4"
    video_file.write_text("dummy")

    out = tmp_path / "out"
    task = FormatConvertTask(input_path=DEFAULT_INPUT_PATH, output_path=out, runtime=_RUNTIME)
    item = {"video_path": str(video_file), "video_id": "bad", "id": 20}
    result = task.process_once(item)
    assert result == item

    info = json.loads((out / "log" / "info" / "bad.json").read_text())
    fc = info["acquisition_info"]["format_convert"]
    assert fc["is_valid"] is False
    assert fc["format_convert"] is True

    delivery = json.loads((out / "output" / "bad.json").read_text())
    assert delivery["is_valid"] is False


def test_run_with_workers(tmp_path: Path) -> None:
    """100 synthetic items pointing at one real video -> 2 workers all succeed."""
    video_path = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (64, 48))
    for i in range(3):
        writer.write(np.full((48, 64, 3), i * 80, dtype=np.uint8))
    writer.release()

    capture = cv2.VideoCapture(str(video_path))
    try:
        assert capture.isOpened(), "test fixture video is not decodable"
        readable, frame = capture.read()
        assert readable and frame is not None, "test fixture video is not decodable"
    finally:
        capture.release()

    items = MockData.items(100, fields={"video_path": str(video_path)})
    source = tmp_path / "src.json"
    MockData.write(items, source)
    out = tmp_path / "out"
    task = FormatConvertTask(
        input_path=source,
        output_path=out,
        runtime=dict(num_workers=2, device="cpu", workers_per_gpu=1, overwrite=False),
    )
    result = task.run()
    assert result["total"] == 100
    assert result["success"] == 100
    assert result["failed"] == 0

    for item in items:
        key = item["video_id"]
        delivery = json.loads((out / "output" / f"{key}.json").read_text())
        assert delivery["is_valid"] is True
        assert "acquisition_info" not in delivery
        info = json.loads((out / "log" / "info" / f"{key}.json").read_text())
        bookkeeping = info["acquisition_info"]["format_convert"]
        assert bookkeeping["is_valid"] is True
        assert bookkeeping["format_convert"] is True


def test_output_structure(tmp_path: Path) -> None:
    """Bookkeeping JSON has acquisition_info -> format_convert -> is_valid."""
    out = tmp_path / "out"
    task = FormatConvertTask(input_path=DEFAULT_INPUT_PATH, output_path=out, runtime=_RUNTIME)
    item = {"id": 2, "video_id": "item2"}  # no video_path -> skips can_read_video entirely
    task.process_once(item)

    data = json.loads((out / "log" / "info" / "item2.json").read_text())
    ai = data["acquisition_info"]
    assert "format_convert" in ai
    fc = ai["format_convert"]
    assert "is_valid" in fc
    assert fc["is_valid"] is False
    assert fc["format_convert"] is False
    assert fc["invalid_reason"] == "missing video_path"


# ---------------------------------------------------------------------------
# Real-data integration test (skipped when data file absent)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not DEFAULT_INPUT_PATH.exists(),
    reason=f"Real test data not available at {DEFAULT_INPUT_PATH}",
)
def test_with_real_data(tmp_path: Path, monkeypatch) -> None:
    """Load real teat.json and run FormatConvertTask with monkeypatched can_read_video."""
    from common import DataLoader

    loader = DataLoader(DEFAULT_INPUT_PATH)
    items = loader.fetch_all()
    assert len(items) > 0
    for i, it in enumerate(items):
        it["video_id"] = f"real{i}"

    input_file = tmp_path / "real_input.json"
    MockData.write(items, input_file)

    out = tmp_path / "real_data"
    task = FormatConvertTask(
        input_path=input_file,
        output_path=out,
        runtime=dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False),
    )
    # Bypass real fs / cv2 I/O
    monkeypatch.setattr(task, "can_read_video", lambda video_path: True)

    for item in items:
        task.process_once(item)

    # Each item produces one delivery file and one bookkeeping file in log/info/.
    delivery_files = list((out / "output").glob("*.json"))
    info_files = list((out / "log" / "info").glob("*.json"))
    assert len(delivery_files) == len(items)
    assert len(info_files) == len(items)
