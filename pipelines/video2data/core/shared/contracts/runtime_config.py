"""Shared runtime configuration validation used by runtime and stage modules."""
import re
from pathlib import Path

from video2data.core.shared.contracts import reject_embedded_secrets

REMOVED_FIELD_NAMES = ("qwen", "annotation_workers", "phash_distance")


class ConfigError(ValueError):
    """A user-facing configuration error."""


def reject_removed_config_fields(value, prefix=""):
    """Reject retired Qwen/annotation/pHash/tasks settings with their exact path."""
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key in REMOVED_FIELD_NAMES:
                raise ConfigError("removed_config_field: " + path)
            if key == "tasks" and not prefix:
                raise ConfigError("removed_config_field: tasks")
            reject_removed_config_fields(child, path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_removed_config_fields(child, f"{prefix}[{index}]")


def validate_config(config):
    reject_embedded_secrets(config)
    reject_removed_config_fields(config)
    for removed in ("trajectory", "pi3"):
        if removed in config:
            raise ValueError(removed + "_config_removed")
    root = Path(config["root"])
    if not root.is_absolute() or root.resolve() in {Path("/"), Path.home()}:
        raise ValueError("unsafe_processing_root")
    limit = config.get('batch_limit', 16)
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError('invalid_batch_limit')
    if config.get('lineage_naming') not in {None, 'zh_v1', 'zh_v2'}:
        raise ValueError('unknown_lineage_naming')
    if type(config["gpu_enabled"]) is not bool or not 1 <= len(config["inputs"]) <= limit:
        raise ValueError("invalid_scope")
    seen = set()
    for row in config["inputs"]:
        if row.get("kind") == "spatialvid":
            raise ValueError("spatialvid_input_removed")
        sid = row["sample_id"]
        if not re.fullmatch(r"[a-z0-9_]{1,120}", sid) or sid in seen:
            raise ValueError("invalid_sample_id")
        seen.add(sid)
        for entry in [row] + row.get("sidecars", []):
            p = Path(entry["path"])
            if not p.is_absolute() or p.is_symlink() or p.resolve().is_relative_to(root.resolve()):
                raise ValueError("unsafe_input_path")
            if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                raise ValueError("invalid_sha256")
    return config
