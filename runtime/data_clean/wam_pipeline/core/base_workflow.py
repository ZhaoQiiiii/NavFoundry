import shutil
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from wam_pipeline.core.base_task import BaseTask
from wam_pipeline.common import get_logger, set_log_dir, layout


class BaseWorkflow(ABC):
    """Base class for workflows: owns the output-directory lifecycle.

    ``run()`` is a template method that prepares the output directory, runs the
    tasks (via the abstract :meth:`run_tasks`), and cleans up afterwards.
    Subclasses implement :meth:`build_workflow` (to populate ``self.tasks``) and
    :meth:`run_tasks` (to execute them).
    """

    def __init__(self, name: str = "workflow", config: Optional[dict] = None,
                 config_path: Optional[str] = None) -> None:
        self.name = name
        self.tasks: list[BaseTask] = []
        self.config = config
        self.config_path = config_path
        self.logger = get_logger(f"workflow.{self.name}")

    def add_task(self, task: BaseTask) -> None:
        """add a task to the workflow"""
        self.tasks.append(task)

    def build_workflow(self) -> None:
        """build the workflow"""
        pass

    # ---- lifecycle ----

    @property
    def output_dir(self) -> Optional[Path]:
        """Output directory from ``config["data"]["output_path"]`` if present."""
        if not self.config:
            return None
        output_path = self.config.get("data", {}).get("output_path")
        return Path(output_path) if output_path else None

    def prepare_output(self) -> None:
        """Create the run's directory skeleton, snapshot config, route logs.

        Lays out ``output_dir`` as::

            output/        delivery JSON (per item)
            config/        config snapshot (config_<run_ts>.py)
            log/info/      per-item bookkeeping
            log/summary/   per-task run summaries
            temp/          transient files (removed on completion)

        A single ``run_ts`` is generated here and shared by the config snapshot
        and the relocated log file, so a run's config and log line up.

        No-op when no output directory is configured (e.g. empty test configs).
        """
        out = self.output_dir
        if out is None:
            return

        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        log_dir = layout.log_dir(out)
        # Per-episode delivery dirs mirror the source tree and are created on
        # demand by the saver/task, so there is no shared delivery root to mkdir.
        layout.config_dir(out).mkdir(parents=True, exist_ok=True)
        layout.info_dir(out).mkdir(parents=True, exist_ok=True)
        layout.summary_dir(out).mkdir(parents=True, exist_ok=True)
        layout.temp_dir(out).mkdir(parents=True, exist_ok=True)

        # Snapshot the originating config file, tagged with the run timestamp.
        if self.config_path:
            try:
                shutil.copyfile(
                    self.config_path,
                    layout.config_dir(out) / f"config_{run_ts}.py",
                )
            except OSError as e:
                self.logger.warning("Failed to copy config snapshot: %s", e)
        else:
            self.logger.warning("No config_path provided; skipping config snapshot")

        # Move the run's log file into output_dir/log/, sharing run_ts.
        set_log_dir(str(log_dir), name=self.name, timestamp=run_ts)

    def cleanup_temp(self) -> None:
        """Remove ``output_dir/temp/`` once all tasks have finished."""
        out = self.output_dir
        if out is None:
            return
        temp_dir = layout.temp_dir(out)
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Template method: prepare → run tasks → cleanup."""
        self.prepare_output()
        try:
            return self.run_tasks(*args, **kwargs)
        finally:
            self.cleanup_temp()

    @abstractmethod
    def run_tasks(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the workflow's tasks. Subclasses must implement this."""
        ...

    def info(self) -> str:
        """output the workflow logs"""
        return f"Workflow: {self.name}"
