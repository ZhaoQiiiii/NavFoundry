"""ZeroFoundry WAM training-package reader."""

from .contract import (
    ContractError,
    PROFILE,
    SCHEMA_VERSION,
    load_batch,
    validate_dataset,
)

__all__ = [
    "ContractError",
    "PROFILE",
    "SCHEMA_VERSION",
    "load_batch",
    "validate_dataset",
]
