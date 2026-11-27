"""Manipulation captioning operator (segment-level).

Adds nothing per-segment beyond the shared base (no camera hint). The
whole-video task pass is driven by the configured task field (default
task=["task_text"]); per-segment subtask captions come from the subtask fields.

No operator-specific config block. The global task overview is driven by
prompt_fields.task (default ["task_text"]); subtasks by prompt_fields.subtask.
"""

from wm_pipeline.tasks.annotation.caption.prompt import manipulation_prompt
from wm_pipeline.tasks.annotation.caption.base import BaseCaptionTask


class ManipulationCaptionTask(BaseCaptionTask):
    """Caption manipulation clips: per-segment subtasks + optional global task."""

    def _task_name(self) -> str: return "caption_manipulation"
    def _section_key(self) -> str: return "caption_manipulation"
    def _caption_type(self) -> str: return "manipulation"
    def _prompts(self) -> dict: return manipulation_prompt
