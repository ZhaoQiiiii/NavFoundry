"""Validate ZeroFoundry collection configs and emit shell-safe variables."""

import copy
import math
import os
import shlex

from config_loader import ConfigError, load_config_chain

PROFILE = "zero-foundry-collection"
TARGET_TYPES = ("point",)

TOP_KEYS = {
    "profile", "container", "paths", "dataset",
    "preprocess", "collection", "task", "wam_export",
}
SECTION_KEYS = {
    "container": {"name", "image", "renderer_image", "visualization_mode"},
    "paths": {"datasets_dir", "data_output_dir"},
    "dataset": {"name", "target_scene", "target_type"},
    "preprocess": {"denoise"},
    "denoise": {"max_size", "min_opacity", "sor_neighbors", "sor_std_ratio"},
    "collection": {
        "max_scenes", "max_vel", "lidar_render_enabled",
        "record_color", "record_depth", "capture_fps",
    },
    "task": {"groups", "targets"},
    "wam_export": {
        "enabled", "phases", "v_cmd_mps", "output_dir",
        "camera_pitch_deg",
    },
}


def _section(config, name):
    value = config.get(name)
    if value is None:
        raise ConfigError("collection_config_missing: %s" % name)
    if not isinstance(value, dict):
        raise ConfigError("collection_config_type: %s 必须是映射" % name)
    return value


def _check_keys(mapping, section_name, prefix):
    allowed = TOP_KEYS if section_name == "top" else SECTION_KEYS[section_name]
    for key in mapping:
        if key not in allowed:
            dotted = "%s.%s" % (prefix, key) if prefix else str(key)
            raise ConfigError("collection_config_unknown_key: %s" % dotted)


def _text(mapping, key, path, allow_empty=False):
    value = mapping.get(key)
    if value is None:
        raise ConfigError("collection_config_missing: %s" % path)
    if not isinstance(value, str):
        raise ConfigError("collection_config_type: %s 必须是字符串" % path)
    if not allow_empty and not value.strip():
        raise ConfigError("collection_config_missing: %s" % path)
    return value


def _number(mapping, key, path):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError("collection_config_type: %s 必须是数字" % path)
    return value


def _integer(mapping, key, path, minimum=0):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError("collection_config_type: %s 必须是整数" % path)
    if value < minimum:
        raise ConfigError(
            "collection_config_range: %s 必须 >= %d" % (path, minimum))
    return value


def _boolean(mapping, key, path):
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise ConfigError("collection_config_type: %s 必须是布尔值" % path)
    return value


def validate_config(config):
    """Reject unknown fields and invalid values; never reads the environment."""
    _check_keys(config, "top", "")
    if config.get("profile") != PROFILE:
        raise ConfigError(
            "collection_config_identity_invalid: profile 必须是 %s" % PROFILE)

    container = _section(config, "container")
    _check_keys(container, "container", "container")
    if container.get("visualization_mode") is False:
        container["visualization_mode"] = "off"
    elif container.get("visualization_mode") is True:
        container["visualization_mode"] = "local"
    _text(container, "name", "container.name")
    _text(container, "image", "container.image")
    _text(container, "renderer_image", "container.renderer_image")
    mode = _text(container, "visualization_mode", "container.visualization_mode")
    if mode not in ("local", "off"):
        raise ConfigError(
            "collection_config_invalid_visualization_mode: %s" % mode)

    paths = _section(config, "paths")
    _check_keys(paths, "paths", "paths")
    datasets_dir = _text(paths, "datasets_dir", "paths.datasets_dir")
    if not os.path.isabs(datasets_dir):
        raise ConfigError(
            "collection_config_datasets_dir_absolute: paths.datasets_dir "
            "必须是绝对路径: %s" % datasets_dir)
    _text(paths, "data_output_dir", "paths.data_output_dir", allow_empty=True)

    dataset = _section(config, "dataset")
    _check_keys(dataset, "dataset", "dataset")
    _text(dataset, "name", "dataset.name")
    _text(dataset, "target_scene", "dataset.target_scene", allow_empty=True)
    target_type = _text(dataset, "target_type", "dataset.target_type")
    if target_type not in TARGET_TYPES:
        raise ConfigError(
            "collection_config_invalid_target_type: %s（可选: %s）"
            % (target_type, ", ".join(TARGET_TYPES)))

    preprocess = _section(config, "preprocess")
    _check_keys(preprocess, "preprocess", "preprocess")
    denoise = preprocess.get("denoise")
    if not isinstance(denoise, dict):
        raise ConfigError(
            "collection_config_type: preprocess.denoise 必须是映射")
    _check_keys(denoise, "denoise", "preprocess.denoise")
    if _number(denoise, "max_size", "preprocess.denoise.max_size") <= 0:
        raise ConfigError(
            "collection_config_range: preprocess.denoise.max_size 必须 > 0")
    min_opacity = _number(
        denoise, "min_opacity", "preprocess.denoise.min_opacity")
    if not 0 <= min_opacity <= 1:
        raise ConfigError(
            "collection_config_range: preprocess.denoise.min_opacity 必须在 0..1")
    _integer(denoise, "sor_neighbors", "preprocess.denoise.sor_neighbors", 1)
    if _number(denoise, "sor_std_ratio", "preprocess.denoise.sor_std_ratio") <= 0:
        raise ConfigError(
            "collection_config_range: preprocess.denoise.sor_std_ratio 必须 > 0")

    collection = _section(config, "collection")
    _check_keys(collection, "collection", "collection")
    _integer(collection, "max_scenes", "collection.max_scenes", 0)
    max_vel = collection.get("max_vel", 3.0)
    if isinstance(max_vel, bool) or not isinstance(max_vel, (int, float)):
        raise ConfigError(
            "collection_config_type: collection.max_vel 必须是数字")
    if not math.isfinite(float(max_vel)) or float(max_vel) <= 0:
        raise ConfigError(
            "collection_config_range: collection.max_vel 必须 > 0")
    collection["max_vel"] = float(max_vel)
    _boolean(collection, "lidar_render_enabled",
             "collection.lidar_render_enabled")
    record_color = collection.get("record_color", True)
    if not isinstance(record_color, bool):
        raise ConfigError(
            "collection_config_type: collection.record_color 必须是布尔值")
    collection["record_color"] = record_color
    record_depth = collection.get("record_depth", True)
    if not isinstance(record_depth, bool):
        raise ConfigError(
            "collection_config_type: collection.record_depth 必须是布尔值")
    collection["record_depth"] = record_depth
    if not record_color and not record_depth:
        raise ConfigError(
            "collection_config_capture_disabled: "
            "collection.record_color 和 collection.record_depth 不能同时为 false")
    capture_fps = collection.get("capture_fps", 30)
    if isinstance(capture_fps, bool) or not isinstance(capture_fps, int):
        raise ConfigError(
            "collection_config_type: collection.capture_fps 必须是整数")
    if capture_fps != 30:
        raise ConfigError(
            "collection_config_range: collection.capture_fps 仅支持 30")
    collection["capture_fps"] = capture_fps
    task = _section(config, "task")
    _check_keys(task, "task", "task")
    _integer(task, "groups", "task.groups", 1)
    if "targets" not in task:
        raise ConfigError(
            "collection_config_targets_required: %s 任务需要 task.targets"
            % target_type)
    _integer(task, "targets", "task.targets", 1)

    _validate_wam_export(config)
    if config["wam_export"]["enabled"] and not collection["record_depth"]:
        raise ConfigError(
            "collection_config_wam_depth_required: "
            "wam_export.enabled 需要 collection.record_depth 为 true；"
            "彩色图可选")


def _validate_wam_export(config):
    """Validate optional WAM export settings and fill defaults in place."""
    section = config.get("wam_export")
    if section is None:
        section = {}
        config["wam_export"] = section
    if not isinstance(section, dict):
        raise ConfigError(
            "collection_config_type: wam_export 必须是映射")
    _check_keys(section, "wam_export", "wam_export")

    enabled = section.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError(
            "collection_config_type: wam_export.enabled 必须是布尔值")
    section["enabled"] = enabled

    phases = section.get("phases", [1, 2])
    if not isinstance(phases, (list, tuple)) or not phases:
        raise ConfigError(
            "collection_config_type: wam_export.phases 必须是非空列表")
    normalized = []
    for phase in phases:
        if isinstance(phase, bool) or not isinstance(phase, int) \
                or phase not in (1, 2):
            raise ConfigError(
                "collection_config_range: wam_export.phases 仅支持 1、2")
        if phase in normalized:
            raise ConfigError(
                "collection_config_range: wam_export.phases 不能重复")
        normalized.append(phase)
    section["phases"] = sorted(normalized)

    v_cmd = section.get("v_cmd_mps")
    if v_cmd is not None:
        if isinstance(v_cmd, bool) or not isinstance(v_cmd, (int, float)):
            raise ConfigError(
                "collection_config_type: wam_export.v_cmd_mps 必须是数字或 null")
        if not math.isfinite(float(v_cmd)) or float(v_cmd) <= 0:
            raise ConfigError(
                "collection_config_range: wam_export.v_cmd_mps 必须 > 0 或 null")
        v_cmd = float(v_cmd)
    section["v_cmd_mps"] = v_cmd

    output = section.get("output_dir", "")
    if not isinstance(output, str):
        raise ConfigError(
            "collection_config_type: wam_export.output_dir 必须是字符串")
    section["output_dir"] = output

    pitch = section.get("camera_pitch_deg")
    if pitch is not None:
        if isinstance(pitch, bool) or not isinstance(pitch, (int, float)):
            raise ConfigError(
                "collection_config_type: "
                "wam_export.camera_pitch_deg 必须是数字或 null")
        pitch = float(pitch)
        if not math.isfinite(pitch):
            raise ConfigError(
                "collection_config_range: "
                "wam_export.camera_pitch_deg 必须是有限值")
    section["camera_pitch_deg"] = pitch


def resolve_paths(config, base_dir):
    """Resolve a relative data_output_dir against the declaring config dir."""
    resolved = copy.deepcopy(config)
    output = resolved["paths"].get("data_output_dir", "")
    if output and not os.path.isabs(output):
        resolved["paths"]["data_output_dir"] = os.path.normpath(
            os.path.join(base_dir, output))
    return resolved


def load_collection_config(path, within=None):
    """Load, validate, and path-resolve a collection config."""
    merged, sources, _identity = load_config_chain(path)
    if within:
        root = os.path.realpath(within)
        for source in sources:
            real = os.path.realpath(source)
            if real != root and not real.startswith(root + os.sep):
                raise ConfigError(
                    "collection_config_path_outside: %s 不在 %s 下"
                    % (real, root))
    validate_config(merged)
    resolved = resolve_paths(merged, os.path.dirname(os.path.abspath(path)))
    return resolved, sources


def _line(name, value):
    return "export %s=%s" % (name, shlex.quote(str(value)))


def emit_shell(config):
    """Return shell-safe export lines for the collection scripts."""
    container = config["container"]
    paths = config["paths"]
    dataset = config["dataset"]
    denoise = config["preprocess"]["denoise"]
    collection = config["collection"]
    task = config["task"]
    wam_export = config["wam_export"]

    lines = [
        _line("CONTAINER_NAME", container["name"]),
        _line("CONTAINER_IMAGE", container["image"]),
        _line("CONTAINER_RENDERER_IMAGE", container["renderer_image"]),
        _line("VISUALIZATION_MODE", container["visualization_mode"]),
        _line("DATASETS_DIR", paths["datasets_dir"]),
        _line("DATA_OUTPUT_DIR", paths.get("data_output_dir", "")),
        _line("DATASET_NAME", dataset["name"]),
        _line("TARGET_SCENE_NAME", dataset.get("target_scene", "")),
        _line("TARGET_TYPE", dataset["target_type"]),
        _line("DENOISE_MAX_SIZE", denoise["max_size"]),
        _line("DENOISE_MIN_OPACITY", denoise["min_opacity"]),
        _line("DENOISE_SOR_NEIGHBORS", denoise["sor_neighbors"]),
        _line("DENOISE_SOR_STD_RATIO", denoise["sor_std_ratio"]),
        _line("MAX_SCENES_NUM", collection["max_scenes"]),
        _line("MAX_VEL", collection["max_vel"]),
        _line("LIDAR_RENDER_ENABLED",
              "True" if collection["lidar_render_enabled"] else "False"),
        _line("RECORD_COLOR",
              "True" if collection["record_color"] else "False"),
        _line("RECORD_DEPTH",
              "True" if collection["record_depth"] else "False"),
        _line("CAPTURE_FPS", collection["capture_fps"]),
        _line("TASK_GROUPS_NUM", task["groups"]),
        _line("WAM_EXPORT_ENABLED",
              "True" if wam_export["enabled"] else "False"),
        _line("WAM_EXPORT_PHASES",
              ",".join(str(phase) for phase in wam_export["phases"])),
        _line("WAM_V_CMD_MPS",
              "" if wam_export["v_cmd_mps"] is None
              else wam_export["v_cmd_mps"]),
        _line("WAM_EXPORT_OUTPUT_DIR", wam_export["output_dir"]),
        _line("WAM_CAMERA_PITCH_DEG",
              "" if wam_export["camera_pitch_deg"] is None
              else wam_export["camera_pitch_deg"]),
    ]
    if "targets" in task:
        lines.append(_line("TARGETS_NUM", task["targets"]))
    return lines
