"""统一配置的段读取接口：任务设置、视频模板与批次计划。

带 `schema_version` 的文件按统一配置严格校验；没有该字段的显式路径按
外部旧格式原样读取。统一配置非法时直接报错，不降级为 legacy。
"""
from pathlib import Path

from video2data.shared.configs.run_config import (
    CONFIG_PROFILES,
    ConfigError,
    deep_merge,
    load_run_config,
    read_config,
    runtime_template,
)

def _load(path):
    """Return (data, unified); the profile identity or extends marks the unified format."""
    path = Path(path)
    data = read_config(path)
    if "extends" not in data and data.get("profile") not in CONFIG_PROFILES:
        return data, False
    return load_run_config(path), True


def _section(config, name):
    value = config.get(name) or {}
    if not isinstance(value, dict):
        raise ConfigError(f"config_section_invalid: {name}")
    return value


def load_video_template(path):
    """Build the video branch runtime template, applying branch overrides."""
    data, unified = _load(path)
    if not unified:
        return data
    video = _section(_section(data, "workflows"), "video_to_review")
    template = runtime_template(data)
    overrides = video.get("runtime_overrides")
    if isinstance(overrides, dict) and overrides:
        template = deep_merge(template, overrides)
    return template


def load_video_source_kind(path):
    """Return register.source_kind; legacy templates default to unknown."""
    data, unified = _load(path)
    if not unified:
        return "unknown"
    return _section(data, "register").get("source_kind", "unknown")


