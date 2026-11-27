"""Config-driven format-conversion operator (source episode -> training hdf5)."""

from wam_pipeline.tasks.acquisition.data_convert.task_format_convert import (
    FormatConvertTask,
)

__all__ = ["FormatConvertTask"]
