"""Shared mock utilities for pipeline tests.

Provides:
    MockData       — configurable test data generator (items, configs)
    MockTask       — configurable BaseTask subclass (success/skip/fail modes)
    MockWorkflow   — configurable BaseWorkflow subclass (config-driven)
"""

import json
from pathlib import Path
from typing import Any

from video2data.common import DataSaver
from video2data.common.base.base_task import BaseTask
from video2data.common.base.base_workflow import BaseWorkflow


# ═════════════════════════════════════════════════════════════════════════════
# MockData — reusable test data generator
# ═════════════════════════════════════════════════════════════════════════════

class MockData:
    """Generate test items, configs, and data files."""

    @staticmethod
    def items(
        n: int = 10,
        *,
        fields: dict[str, Any] | None = None,
        fail_for: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate ``n`` test items with ``video_path``, ``video_id`` and ``id``.

        Args:
            n: Number of items.
            fields: Extra key-value pairs added to every item.
            fail_for: If set, every item gets ``_fail_for=<fail_for>``.
        """
        result = []
        for i in range(n):
            item: dict[str, Any] = {
                "video_path": f"/tmp/vid_{i}.mp4", "video_id": f"vid{i}", "id": i,
            }
            if fields:
                item.update(fields)
            if fail_for:
                item["_fail_for"] = fail_for
            result.append(item)
        return result

    @staticmethod
    def items_with_markers(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Generate items from per-item specs.

        Each spec dict may have: ``id``, ``video_path``, ``video_id``, ``_fail_on``,
        plus any custom fields.
        """
        result = []
        for i, spec in enumerate(specs):
            item = {
                "video_path": spec.get("video_path", f"/tmp/vid_{i}.mp4"),
                "video_id": spec.get("video_id", f"vid{i}"),
                "id": spec.get("id", i),
            }
            for key, val in spec.items():
                if key not in ("id", "video_path", "video_id"):
                    item[key] = val
            result.append(item)
        return result

    @staticmethod
    def workflow_config(
        *,
        input_path: str | None = None,
        output_path: str | None = None,
        tasks: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Generate a workflow config dict matching ``wm_config.py`` format.

        Args:
            input_path: Data input path.
            output_path: Data output path.
            tasks: ``{task_name: {num_workers, device, ...}}`` mapping. These
                stay flat here; ``MockTask`` packs them into the required
                ``runtime`` block when ``MockWorkflow.build_workflow`` constructs
                each task.
        """
        return {
            "name": "test_workflow",
            "data": {
                "input_path": input_path or "PLACEHOLDER_INPUT_PATH",
                "output_path": output_path or "PLACEHOLDER_OUTPUT_PATH",
            },
            "tasks": tasks or {"mock": {"num_workers": 1, "device": "cpu"}},
        }

    @staticmethod
    def write(items: list[dict], path: Path) -> Path:
        """Write items as a JSON array to *path*."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, indent=2))
        return path


# ═════════════════════════════════════════════════════════════════════════════
# MockTask — configurable BaseTask for testing
# ═════════════════════════════════════════════════════════════════════════════

class MockTask(BaseTask):
    """Configurable ``BaseTask`` subclass for unit and integration tests.

    Constructor kwargs (all optional):
        ``input_path``, ``output_path`` — forwarded to ``build_task()``.
        ``_process_mode`` — ``"success"`` (default), ``"skip"`` (returns
            ``None``), or ``"fail"`` (raises ``RuntimeError``).  Controls
            ``process_once()`` behavior.
        ``_saver_section`` — optional DataSaver section name (default
            ``None`` = no section nesting).
        ``_task_name`` — task name for DataSaver writers and logging
            (default ``"mock"``).
        All other kwargs become ``self.config`` → ``self.params``
        (``device``, ``num_workers``, ``workers_per_gpu``).

    Per-item override: items with ``_fail_on == self._task_name`` are
    treated as invalid regardless of ``_process_mode``.
    """

    def __init__(
        self,
        input_path: str = "/tmp/dummy.json",
        output_path: str = "/tmp/dummy_out",
        _process_mode: str = "success",
        _saver_section: str | None = None,
        _task_name: str = "mock",
        num_workers: int = 1,
        device: str = "cpu",
        workers_per_gpu: int = 1,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> None:
        self._input_path = Path(input_path)
        self._output_path = Path(output_path)
        config = dict(kwargs)
        config["runtime"] = {"num_workers": num_workers, "device": device,
                             "workers_per_gpu": workers_per_gpu, "overwrite": overwrite}
        config["_task_name"] = _task_name
        config["_saver_section"] = _saver_section
        config["_process_mode"] = _process_mode
        super().__init__(name=_task_name, config=config)
        # BaseTask.__init__ only extracts runtime params into self.params;
        # explicitly add behavior attrs for multiprocessing survival.
        self.params["_task_name"] = _task_name
        self.params["_saver_section"] = _saver_section
        self.params["_process_mode"] = _process_mode
        # replace saver with section-aware one if requested
        if _saver_section is not None:
            self.saver = DataSaver(self.output_path, info_section=_saver_section)

    def build_task(self) -> None:
        """Set input and output paths."""
        self.input_path = self._input_path
        self.output_path = self._output_path

    def process_once(self, item: dict) -> Any:
        """Process one item.

        Behavior controlled by ``_process_mode`` and per-item ``_fail_on``:

        - ``_fail_on == self._task_name`` → record info ``is_valid=False`` and
          return ``None`` (task-level failure; does not invalidate the whole
          video, so downstream tasks still accumulate).
        - ``_process_mode == "fail"`` → raise ``RuntimeError``.
        - ``_process_mode == "skip"`` → record success info, return ``None``.
        - otherwise → record success info + delivery, return item.
        """
        name = self.params["_task_name"]

        if item.get("_fail_on") == name:
            self.saver.save_info(
                item, name, {"processed": False},
                is_valid=False, invalid_reason="mock fail marker",
            )
            self.saver.save_result(item)
            return None

        if self.params["_process_mode"] == "fail":
            raise RuntimeError(f"Mock failure for {name}")

        self.saver.save_info(
            item, name, {"processed": True, "item_id": item.get("id")},
            is_valid=True,
        )
        self.saver.save_result(item, is_valid=True)

        if self.params["_process_mode"] == "skip":
            return None
        return item


# ═════════════════════════════════════════════════════════════════════════════
# MockWorkflow — configurable BaseWorkflow for testing
# ═════════════════════════════════════════════════════════════════════════════

class MockWorkflow(BaseWorkflow):
    """Configurable ``BaseWorkflow`` for integration testing.

    Config format used by the ``BaseWorkflow`` tests::

        {
            "name": "test_workflow",
            "data": {"input_path": "...", "output_path": "..."},
            "tasks": {
                "task_a": {"num_workers": 2, "device": "cpu"},
                "task_b": {"num_workers": 1},
            }
        }

    ``build_workflow()`` creates one ``MockTask`` per entry, wiring
    ``input_path``, ``output_path``, and per-task kwargs.
    """

    def __init__(self, config: dict[str, Any] | None = None,
                 config_path: str | None = None) -> None:
        name = config.get("name", "mock_workflow") if config else "mock_workflow"
        super().__init__(name=name, config=config, config_path=config_path)

    def build_workflow(self) -> None:
        """Create tasks from ``self.config``."""
        if not self.config:
            return
        data = self.config.get("data", {})
        input_path = data.get("input_path", "/tmp/dummy.json")
        output_path = data.get("output_path", "/tmp/dummy_out")
        tasks_cfg = self.config.get("tasks", {})

        for _, (task_name, task_cfg) in enumerate(tasks_cfg.items()):
            task = MockTask(
                input_path=input_path,
                output_path=output_path,
                _task_name=task_name,
                _saver_section=f"{task_name}_info",
                **task_cfg,
            )
            self.add_task(task)

    def run_tasks(self, *args: Any, **kwargs: Any) -> list[dict[str, int]]:
        """Run all tasks sequentially. Returns list of result dicts."""
        results = []
        for task in self.tasks:
            results.append(task.run())
        return results
