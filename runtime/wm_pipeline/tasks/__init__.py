from wm_pipeline.tasks.acquisition.task_format_convert import FormatConvertTask
from wm_pipeline.tasks.segmentation.task_fixed_clip import FixedClipTask
from wm_pipeline.tasks.annotation.caption import (
    LocomotionCaptionTask,
    ManipulationCaptionTask,
)
from wm_pipeline.tasks.annotation.camera_pose import VipeTask

__all__ = [
    "FormatConvertTask",
    "FixedClipTask",
    "LocomotionCaptionTask",
    "ManipulationCaptionTask",
    "VipeTask",
]
