"""Integration tests for worker auto-restart in BaseTask.run()."""

import multiprocessing.queues as mpq
import unittest.mock as mock
from pathlib import Path

import pytest

from video2data.tests.mocks import MockData, MockTask


# ── Crash-simulating task variants ────────────────────────────────────────────


class CrashOnceMockTask(MockTask):
    """MockTask that crashes once on specific item ids, then succeeds on restart.

    Uses a file marker under ``output_path/.crash_marker/`` so that restarted
    workers (fresh processes) skip the crash — simulating a one-time failure
    like an intermittent resource issue.
    """

    def __init__(self, _crash_indices: set[int] = set(), **kwargs):
        super().__init__(**kwargs)
        self.params["_crash_indices"] = _crash_indices

    def process_once(self, item):
        idx = item.get("id")
        if idx in self.params.get("_crash_indices", set()):
            import os
            marker = Path(str(self.output_path)) / ".crash_marker" / f"crashed_{idx}"
            if not marker.exists():
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()
                os._exit(1)  # simulates SIGKILL — finally block NOT executed
        return super().process_once(item)


class CrashAlwaysMockTask(MockTask):
    """MockTask that crashes on specific item ids on **every** attempt.

    Used to verify that ``MAX_RESTARTS=5`` is enforced — after 5 failed
    restarts the worker is abandoned.
    """

    def __init__(self, _crash_indices: set[int] = set(), **kwargs):
        super().__init__(**kwargs)
        self.params["_crash_indices"] = _crash_indices

    def process_once(self, item):
        idx = item.get("id")
        if idx in self.params.get("_crash_indices", set()):
            import os
            os._exit(1)
        return super().process_once(item)


# ── Timeout patching ──────────────────────────────────────────────────────────

_ORIGINAL_MPQ_GET = mpq.Queue.get


def _patched_get(self, timeout: int = 300) -> object:
    """Cap ``timeout`` at 5 s so tests don't wait 300 s per restart cycle."""
    return _ORIGINAL_MPQ_GET(self, timeout=min(timeout, 5))


# ── Test cases ────────────────────────────────────────────────────────────────


class TestWorkerRestart:
    """Integration tests for auto-restart of dead workers."""

    def test_restart_on_crash(self, tmp_path, caplog):
        """3 workers, 6 items. Worker 1 crashes once (on id=3), is restarted,
        and successfully finishes its remaining item."""
        items = MockData.items(6)
        src = tmp_path / "src.json"
        MockData.write(items, src)
        out = tmp_path / "out"

        task = CrashOnceMockTask(
            _crash_indices={3},
            input_path=str(src),
            output_path=str(out),
            _saver_section="mock_info",
            num_workers=3,
            device="cpu",
        )

        with mock.patch.object(mpq.Queue, "get", _patched_get):
            result = task.run()

        assert result == {"total": 6, "success": 6, "failed": 0, "skipped": 0}

        # Worker restart was logged
        restart_logs = [
            r.getMessage()
            for r in caplog.records
            if "restarting" in r.getMessage().lower()
        ]
        assert restart_logs, (
            f"Expected at least one 'restarting' log message, got: "
            f"{[r.getMessage() for r in caplog.records]}"
        )

    def test_restart_exhausted(self, tmp_path, caplog):
        """3 workers, 3 items (1 each). Worker 1's item (id=1) triggers a crash
        on every restart. After MAX_RESTARTS=5 the worker is abandoned."""
        items = MockData.items(3)
        src = tmp_path / "src.json"
        MockData.write(items, src)
        out = tmp_path / "out"

        task = CrashAlwaysMockTask(
            _crash_indices={1},
            input_path=str(src),
            output_path=str(out),
            _saver_section="mock_info",
            num_workers=3,
            device="cpu",
        )

        with mock.patch.object(mpq.Queue, "get", _patched_get):
            result = task.run()

        # Workers 0 (id=0) and 2 (id=2) succeed; worker 1 (id=1) is abandoned.
        assert result == {"total": 3, "success": 2, "failed": 0, "skipped": 0}

        # "giving up" warning was logged
        giving_up = [
            r.getMessage()
            for r in caplog.records
            if "giving up" in r.getMessage().lower()
        ]
        assert giving_up, (
            f"Expected 'giving up' log message, got: "
            f"{[r.getMessage() for r in caplog.records]}"
        )

    def test_no_restart_needed(self, tmp_path, caplog):
        """2 workers, 4 items. No crashes — all finish normally, zero restarts."""
        items = MockData.items(4)
        src = tmp_path / "src.json"
        MockData.write(items, src)
        out = tmp_path / "out"

        task = MockTask(
            input_path=str(src),
            output_path=str(out),
            _saver_section="mock_info",
            num_workers=2,
            device="cpu",
        )

        result = task.run()

        assert result == {"total": 4, "success": 4, "failed": 0, "skipped": 0}

        # No restart-related log messages
        restart_logs = [
            r.getMessage()
            for r in caplog.records
            if "restarting" in r.getMessage().lower()
        ]
        assert not restart_logs, f"Unexpected restart logs: {restart_logs}"
