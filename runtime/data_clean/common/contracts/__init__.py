"""Shared execution contracts. Execution success never implies data acceptance."""
from dataclasses import asdict, dataclass, field
from enum import Enum
import re
import uuid


class Execution(str, Enum):
    NOT_EXECUTED = "not_executed"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class TaskContext:
    run_id: str
    namespace: str
    code_sha256: str
    parameters_sha256: str

    def __post_init__(self):
        uuid.UUID(self.run_id)
        for value in (self.code_sha256, self.parameters_sha256):
            if not re.fullmatch(r"[a-f0-9]{64}", value):
                raise ValueError("invalid_task_identity")


@dataclass(frozen=True)
class TaskResult:
    task: str
    category: str
    context: TaskContext
    execution: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    quality_status: str = "needs_review"
    review_status: str = "pending"
    error_code: str | None = None
    training_eligible: bool = False
    schema_version: str = "task-result-1"

    def __post_init__(self):
        Execution(self.execution)
        if self.training_eligible or self.quality_status not in {"passed", "needs_review", "rejected"}:
            raise ValueError("invalid_quality_or_training_contract")
        if self.execution in {"failed", "blocked"} and not self.error_code:
            raise ValueError("task_error_reason_required")
        if self.execution == "succeeded" and not self.outputs:
            raise ValueError("task_output_required")

    def to_dict(self):
        return asdict(self)


def reject_embedded_secrets(value):
    """Accept env-variable references, never literal credentials in frozen configs."""
    forbidden = {"api_key", "api_keys", "password", "passwd", "authorization", "access_token", "secret_key"}
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in forbidden and child:
                raise ValueError("embedded_credentials_not_allowed_use_environment")
            reject_embedded_secrets(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            reject_embedded_secrets(child)
    elif isinstance(value, str) and re.search(r"(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,})", value):
        raise ValueError("embedded_credentials_not_allowed_use_environment")
