"""Tests for logger file relocation: set_log_dir + set_log_file_name.

These exercise global logging state, so each test injects its own file handler
into a tmp directory and the ``restore_logging`` fixture puts the module
globals + root handlers back afterwards.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest

import video2data.shared.utils.logger as L
from video2data.shared.utils.logger import get_logger, set_log_dir, set_log_file_name


@pytest.fixture
def restore_logging():
    """Snapshot and restore root handlers + module globals around a test."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_file = L._FILE_HANDLER
    saved_console = L._CONSOLE_HANDLER
    saved_configured = L._LOGGING_CONFIGURED
    try:
        yield
    finally:
        for h in root.handlers[:]:
            root.removeHandler(h)
        for h in saved_handlers:
            root.addHandler(h)
        L._FILE_HANDLER = saved_file
        L._CONSOLE_HANDLER = saved_console
        L._LOGGING_CONFIGURED = saved_configured


@pytest.fixture
def fresh_file_handler(tmp_path: Path, restore_logging):
    """Install a known file handler at <tmp>/logs/pipeline_<ts>.log.

    Returns (src_logs_dir, src_file_path).
    """
    src_logs = tmp_path / "logs"
    src_logs.mkdir()
    src_file = src_logs / "pipeline_20260101_000000.log"

    handler = RotatingFileHandler(str(src_file), encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(message)s"))

    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)

    L._FILE_HANDLER = handler
    L._CONSOLE_HANDLER = None
    L._LOGGING_CONFIGURED = True
    return src_logs, src_file


class TestSetLogDir:
    def test_moves_file_to_target_dir(self, tmp_path: Path, fresh_file_handler):
        target = tmp_path / "out" / "log"
        set_log_dir(str(target), name="myworkflow")

        files = list(target.glob("myworkflow_*.log"))
        assert len(files) == 1
        # Timestamp reused from the original file name.
        assert files[0].name == "myworkflow_20260101_000000.log"

    def test_preserves_already_written_content(self, tmp_path: Path, fresh_file_handler):
        get_logger("t").error("before-relocation")

        target = tmp_path / "out" / "log"
        set_log_dir(str(target), name="wf")

        new_file = next(target.glob("wf_*.log"))
        assert "before-relocation" in new_file.read_text()

    def test_new_logs_land_in_new_file(self, tmp_path: Path, fresh_file_handler):
        target = tmp_path / "out" / "log"
        set_log_dir(str(target), name="wf")

        get_logger("t").error("after-relocation")

        new_file = next(target.glob("wf_*.log"))
        assert "after-relocation" in new_file.read_text()

    def test_original_file_removed_after_move(self, tmp_path: Path, fresh_file_handler):
        _, src_file = fresh_file_handler
        target = tmp_path / "out" / "log"
        set_log_dir(str(target), name="wf")
        assert not src_file.exists()

    def test_cross_device_fallback_copies_content(
        self, tmp_path: Path, fresh_file_handler, monkeypatch
    ):
        """When os.replace fails (e.g. cross-filesystem), content is copied."""
        get_logger("t").error("survive-cross-device")

        def _raise(*a, **k):
            raise OSError("Invalid cross-device link")

        monkeypatch.setattr(os, "replace", _raise)

        target = tmp_path / "out" / "log"
        set_log_dir(str(target), name="wf")

        new_file = next(target.glob("wf_*.log"))
        assert "survive-cross-device" in new_file.read_text()


class TestSetLogFileNameCompat:
    def test_renames_within_same_dir(self, tmp_path: Path, fresh_file_handler):
        src_logs, _ = fresh_file_handler
        set_log_file_name("renamed")

        files = list(src_logs.glob("renamed_*.log"))
        assert len(files) == 1
        assert files[0].name == "renamed_20260101_000000.log"
