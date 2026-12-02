"""Data-range filter operator (source episode -> validity json, no hdf5).

Runs before the format-convert operator: reads the source episode.hdf5, checks
each configured source dataset column-by-column against per-ontology
``[min, max]`` bounds (expanded by a global ratio ``tol``), and marks the whole
episode invalid on any out-of-range / NaN value. Emits only a delivery json
carrying ``episode_id`` + ``is_valid``; downstream convert skips invalid
episodes via the DataLoader gate.
"""

try:
    from wam_pipeline.tasks.acquisition.data_filter.task_data_filter import (
        DataFilterTask,
    )
    __all__ = ["DataFilterTask"]
except ImportError:
    # task_data_filter created in later task
    __all__ = []
