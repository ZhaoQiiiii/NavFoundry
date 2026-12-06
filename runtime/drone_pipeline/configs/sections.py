"""统一配置的段读取接口：任务设置、视频模板与批次计划。

带 `schema_version` 的文件按统一配置严格校验；没有该字段的显式路径按
外部旧格式原样读取。统一配置非法时直接报错，不降级为 legacy。
"""
import copy
from pathlib import Path

from drone_pipeline.configs.run_config import (
    CONFIG_PROFILES,
    ConfigError,
    deep_merge,
    load_run_config,
    read_config,
    runtime_template,
)

PRESET_TASKS = {
    "badcase_specialists": ("v1", "v2", "v4"),
    "asset_variations": ("asset", "civilian_flight"),
}
DEFAULT_PRESETS = {"badcase_specialists": "v1", "asset_variations": "asset"}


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


def load_task_settings(path, task, preset=None):
    """Extract one task's settings from a unified config or a legacy file."""
    data, unified = _load(path)
    if not unified:
        if preset is not None:
            raise ConfigError("preset_requires_unified_config")
        return data
    tasks = _section(data, "tasks")
    if task in {"visual_criteria", "feedback_criteria"}:
        if preset is not None:
            raise ConfigError("preset_not_supported_for_task")
        settings = copy.deepcopy(_section(tasks, task))
        if task == "feedback_criteria":
            settings.setdefault("operator", "feedback_criteria")
        return settings
    if task in PRESET_TASKS:
        section = _section(tasks, task)
        presets = _section(section, "presets")
        selected = preset or section.get("default_preset") or DEFAULT_PRESETS[task]
        if selected not in PRESET_TASKS[task]:
            raise ConfigError(f"unknown_{task}_preset: {selected}")
        if selected not in presets:
            raise ConfigError(f"missing_{task}_preset: {selected}")
        return copy.deepcopy(presets[selected])
    if task == "game_art_variations":
        if preset is not None:
            raise ConfigError("preset_not_supported_for_task")
        return copy.deepcopy(_section(tasks, task))
    if task == "background_studio":
        if preset is not None:
            raise ConfigError("preset_not_supported_for_task")
        studio = copy.deepcopy(_section(tasks, task))
        vlm = studio.pop("vlm", None)
        if isinstance(vlm, dict) and vlm.get("enabled") is True:
            observer, rewriter = vlm.get("observer"), vlm.get("rewriter")
            if not isinstance(observer, dict) or not isinstance(rewriter, dict):
                raise ConfigError("background_vlm_requires_observer_and_rewriter")
            studio["vlm"] = {"observer": observer, "rewriter": rewriter}
        return studio
    raise ConfigError(f"unknown_task: {task}")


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
    """Return the unified sources.video.source_kind; legacy templates default to unknown."""
    data, unified = _load(path)
    if not unified:
        return "unknown"
    return _section(_section(data, "sources"), "video").get("source_kind", "unknown")


def load_batch_plan(path):
    """Return the caption batch plan; unified plans default to the common template."""
    data, unified = _load(path)
    if not unified:
        return data
    batch = _section(_section(data, "workflows"), "caption_multisource")
    if "root" not in batch:
        raise ConfigError("missing_caption_batch_root")
    datasets = batch.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ConfigError("missing_caption_batch_datasets")
    return {
        "root": batch["root"],
        "template": batch.get("template") or str(Path(path).resolve()),
        "datasets": copy.deepcopy(datasets),
    }
