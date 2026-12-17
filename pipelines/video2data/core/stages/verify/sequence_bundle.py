"""Independent verification for source-scoped sequence dataset packages.

The verification contract is shared with the sequence exporter, which needs
the same package checks before publishing a staged dataset.
"""

from video2data.core.shared.contracts.sequence_verification import (
    load_sequence_validator,
    sequence_file_names,
    verify_completeness,
    verify_sequence_dataset,
    verify_sequence_records,
)
