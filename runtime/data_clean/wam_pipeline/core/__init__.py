"""Core abstractions: episode_id-keyed base task + base workflow forks."""

from wam_pipeline.core.base_task import BaseTask
from wam_pipeline.core.base_workflow import BaseWorkflow

__all__ = ["BaseTask", "BaseWorkflow"]
