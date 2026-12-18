"""Merge per-tool YAML configs with host-side overlays."""

import os

import yaml

try:
    from .config_loader import (
        ConfigError,
        merge_configs,
        read_config,
    )
except ImportError:  # pragma: no cover - executed as a plain script
    from config_loader import ConfigError, merge_configs, read_config

PATH_KEYS = ("pcd", "pcd_path", "ply", "config", "scene")


def check_absolute_paths(value, path=()):
    """Reject relative values for known path fields anywhere in the config."""
    if isinstance(value, dict):
        for key, child in value.items():
            if (key in PATH_KEYS and isinstance(child, str) and child
                    and not os.path.isabs(child)):
                raise ConfigError(
                    "tool_config_relative_path: %s"
                    % ".".join(path + (str(key),)))
            check_absolute_paths(child, path + (str(key),))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            check_absolute_paths(child, path + (str(index),))


def merge_tool_config(base_path, overlay_paths):
    """Read a tool config, merge overlays, and check path determinism."""
    overlays = [read_config(path) for path in (overlay_paths or [])]
    merged = merge_configs(read_config(base_path), overlays)
    check_absolute_paths(merged)
    return merged


def write_tool_config(config, out_dir, name):
    """Write a merged tool config and return its absolute path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "%s.resolved.yaml" % name)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    return os.path.abspath(path)


def resolve_tool_config(base_path, overlay_paths, out_dir, name):
    """Return the base path when there are no overlays, else a resolved path."""
    base_abs = os.path.abspath(str(base_path))
    if not overlay_paths:
        return base_abs
    merged = merge_tool_config(base_abs, overlay_paths)
    return write_tool_config(merged, out_dir, name)
