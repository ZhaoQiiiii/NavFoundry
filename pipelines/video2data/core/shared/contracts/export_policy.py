"""Shared sequence export policy contract for runtime and stage modules."""

DEFAULT_DATA_FORMAT = "sequence"
DATA_FORMATS = ("sequence",)
TRAINING_EXPORT_OPTIONS = ("history_seconds", "history_min_points",
                           "pts_tolerance_seconds", "frame_offsets_seconds")


class ExportPolicyError(ValueError):
    """A user-facing export policy error."""


def validate_sequence_export_policy(policy):
    """Return a copy of the only supported export policy (sequence)."""
    if policy is None:
        policy = {}
    if not isinstance(policy, dict):
        raise ExportPolicyError("sequence_export_policy_must_be_mapping")
    for option in TRAINING_EXPORT_OPTIONS:
        if option in policy:
            raise ExportPolicyError("training_export_options_removed: " + option)
    data_format = policy.get("data_format", DEFAULT_DATA_FORMAT)
    if data_format not in DATA_FORMATS:
        raise ExportPolicyError(
            "unsupported_data_format: %r; only sequence is supported"
            % (data_format,))
    validated = dict(policy)
    validated["data_format"] = DEFAULT_DATA_FORMAT
    return validated
