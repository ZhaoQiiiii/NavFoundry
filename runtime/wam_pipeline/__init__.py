"""wam pipeline 2.0 — episode_id-keyed acquisition/annotation operators.

Top-level entry points for the wam pipeline: the base task/workflow
abstractions, the concrete workflow runner, and the format-convert operator.
"""

from wam_pipeline.core.base_task import BaseTask
from wam_pipeline.core.base_workflow import BaseWorkflow
from wam_pipeline.workflows.wam_workflow import WamWorkflow
from wam_pipeline.tasks.acquisition.data_convert.task_format_convert import (
    FormatConvertTask,
)

__all__ = ["BaseTask", "BaseWorkflow", "WamWorkflow", "FormatConvertTask"]
