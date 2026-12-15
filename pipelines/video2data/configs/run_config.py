"""统一用户配置：读取、extends/overlay 合并、路径解析与严格 schema 校验。

加载机制对齐 RoboKit：
- `extends:` 相对声明它的文件解析，允许多层继承并检测循环；
- 每一层的相对路径先按该层所在目录转成绝对路径，再参与合并；
- map 深合并，list/scalar 整体替换；
- identity 字段（profile）只能在 base 中定义，overlay 重复相同值会被剥离，改值会被拒绝。
- 旧配置的 `schema_version: zerofoundry-managed-run-v1` 与旧 profile 值继续可读。

机器生成的 manifest/receipt 仍用 JSON；这里只处理用户可编辑的 run 配置。
"""
import copy
import json
import os
from pathlib import Path

import jsonschema
import yaml

from video2data.common.contracts import reject_embedded_secrets
from video2data.common.storage.local import atomic_json, read_json, sha256

CONFIG_PROFILE = "zero-foundry"
LEGACY_CONFIG_PROFILE = "zerofoundry-managed-dataset-v1"
CONFIG_PROFILES = frozenset({CONFIG_PROFILE, LEGACY_CONFIG_PROFILE})
DEFAULT_DATA_FORMAT = "sequence-v1"
DATA_FORMATS = ("sequence-v1",)
TRAINING_EXPORT_OPTIONS = ("history_seconds", "history_min_points",
                           "pts_tolerance_seconds", "frame_offsets_seconds")
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "run_config.schema.json"
IDENTITY_FIELDS = ("profile",)
PATH_FIELDS = {
    "vipe": ("executable", "python", "weights_manifest"),
    "qwen": ("weights_manifest", "path", "python"),
    "pi3": ("source_root", "weights_manifest", "python", "worker", "checkpoint"),
}


class ConfigError(ValueError):
    """A user-facing configuration error."""


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate mapping keys instead of silently keeping the last value."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in seen
            except TypeError:
                # Unhashable keys are reported by SafeLoader as invalid YAML.
                break
            if duplicate:
                raise ValueError("duplicate_config_key")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read_config(path):
    """Read one YAML/JSON file into a dict, rejecting bad or incomplete input."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise ConfigError(f"config_not_found: {path}: {error}") from error
        try:
            config = yaml.load(text, Loader=UniqueKeyLoader)
        except yaml.YAMLError as error:
            raise ConfigError(f"invalid_config_yaml: {path}: {error}") from error
        except ValueError as error:
            raise ConfigError(f"{error}: {path}") from error
    elif suffix == ".json":
        try:
            config = read_json(path)
        except OSError as error:
            raise ConfigError(f"config_not_found: {path}: {error}") from error
        except json.JSONDecodeError as error:
            raise ConfigError(f"invalid_config_json: {path}: {error}") from error
    else:
        raise ConfigError(f"unsupported_config_format: {path}")
    if not isinstance(config, dict):
        raise ConfigError(f"config_root_must_be_mapping: {path}")
    return config


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def merge_configs(base, overlays):
    merged = copy.deepcopy(base)
    for overlay in overlays:
        merged = deep_merge(merged, overlay)
    return merged


def resolve_layer_paths(config, base_dir):
    """Resolve relative paths against the directory of the declaring layer."""
    resolved = copy.deepcopy(config)

    def resolve(value):
        if isinstance(value, str) and value and not os.path.isabs(value):
            return os.path.normpath(os.path.join(base_dir, value))
        return value

    def resolve_fields(values, fields):
        if not isinstance(values, dict):
            return
        for field in fields:
            if field in values:
                values[field] = resolve(values[field])

    run = resolved.get("run")
    if isinstance(run, dict):
        resolve_fields(run, ("input_dir", "work_root", "output_root"))
        videos = run.get("video")
        if isinstance(videos, list):
            run["video"] = [resolve(item) for item in videos]

    models = resolved.get("models")
    if isinstance(models, dict):
        for section, fields in PATH_FIELDS.items():
            resolve_fields(models.get(section), fields)

    tasks = resolved.get("tasks")
    if isinstance(tasks, dict):
        presets = (tasks.get("asset_variations") or {}).get("presets")
        if isinstance(presets, dict):
            for preset in presets.values():
                if not isinstance(preset, dict):
                    continue
                for entry in preset.get("sources") or []:
                    if isinstance(entry, dict):
                        resolve_fields(entry, ("path",))
        studio = tasks.get("background_studio")
        if isinstance(studio, dict):
            resolve_fields(studio, ("root", "public"))
            resolve_fields(studio.get("service"), ("ca_file",))

    workflows = resolved.get("workflows")
    if isinstance(workflows, dict):
        video = workflows.get("video_to_review")
        if isinstance(video, dict):
            resolve_fields(video.get("runtime_overrides"), ("root",))
        generated = workflows.get("generated_video_to_review")
        if isinstance(generated, dict):
            runtime = generated.get("runtime")
            if isinstance(runtime, dict):
                resolve_fields(runtime, ("root", "vendor_cache", "source_csv",
                                         "curation_base_config", "cpu_python"))
                resolve_fields(runtime.get("minimax"),
                               ("python", "model", "lora", "weights_manifest",
                                "quality_debug_root"))
        ros = workflows.get("mine_rosbag_to_review")
        if isinstance(ros, dict):
            resolve_fields(ros.get("runtime"), ("root", "source"))
        batch = workflows.get("caption_multisource")
        if isinstance(batch, dict):
            resolve_fields(batch, ("root", "template"))
            for dataset in batch.get("datasets") or []:
                if isinstance(dataset, dict):
                    resolve_fields(dataset, ("inputs",))
    return resolved


def validate_sequence_export_policy(policy):
    """Return a copy of the only supported export policy (sequence-v1)."""
    if policy is None:
        policy = {}
    if not isinstance(policy, dict):
        raise ConfigError("sequence_export_policy_must_be_mapping")
    for option in TRAINING_EXPORT_OPTIONS:
        if option in policy:
            raise ConfigError("training_export_options_removed: " + option)
    data_format = policy.get("data_format", DEFAULT_DATA_FORMAT)
    if data_format not in DATA_FORMATS:
        raise ConfigError(
            "unsupported_data_format: %r; only sequence-v1 is supported"
            % (data_format,))
    validated = dict(policy)
    validated["data_format"] = DEFAULT_DATA_FORMAT
    return validated


def check_identity(config):
    missing = [key for key in IDENTITY_FIELDS if key not in config]
    if missing:
        raise ConfigError(
            "missing_config_identity: 缺少 %s；identity 必须写在 base 配置顶部"
            % ", ".join(missing))
    if config["profile"] not in CONFIG_PROFILES:
        raise ConfigError(
            f"run_config_schema_invalid: unsupported profile "
            f"{config['profile']!r} at <root>")


def strip_identity(layer, identity, source):
    """Remove matching identity fields from a variant; reject mutations."""
    for key in IDENTITY_FIELDS:
        if key not in layer:
            continue
        if layer[key] != identity[key]:
            raise ConfigError(
                f"overlay_identity_mutation: {key} expected {identity[key]!r}, "
                f"got {layer[key]!r} ({source})")
        layer.pop(key)


def load_config_chain(path, seen=None):
    """Load a config and its extends: chain; return merged, sources, identity."""
    absolute = os.path.abspath(os.fspath(path))
    if seen is None:
        seen = []
    if absolute in seen:
        raise ConfigError(
            "config_extends_cycle: " + " -> ".join(seen + [absolute]))
    data = read_config(absolute)
    extends = data.pop("extends", None)
    layer = resolve_layer_paths(data, os.path.dirname(absolute))
    if not extends:
        if "contract" in layer:
            raise ConfigError("training_contract_removed")
        check_identity(layer)
        identity = {key: layer.get(key) for key in IDENTITY_FIELDS}
        return layer, [absolute], identity
    if not isinstance(extends, str):
        raise ConfigError(
            f"config_extends_invalid: {absolute}: extends 必须是路径字符串")
    parent_path = os.path.abspath(
        os.path.join(os.path.dirname(absolute), extends))
    parent, sources, identity = load_config_chain(
        parent_path, seen + [absolute])
    strip_identity(layer, identity, absolute)
    return merge_configs(parent, [layer]), sources + [absolute], identity


def load_run_config_with_sources(base_path, overlay_paths=None):
    """Merge the extends chain plus explicit overlays and validate."""
    merged, sources, identity = load_config_chain(base_path)
    overlays = []
    for overlay_path in (overlay_paths or []):
        absolute = os.path.abspath(os.fspath(overlay_path))
        layer = resolve_layer_paths(
            read_config(absolute), os.path.dirname(absolute))
        if "extends" in layer:
            raise ConfigError(
                f"config_extends_not_allowed_in_overlay: {absolute}")
        strip_identity(layer, identity, absolute)
        overlays.append(layer)
        sources.append(absolute)
    merged = merge_configs(merged, overlays)
    validate_run_config(merged)
    return merged, sources


def load_run_config(base_path, overlay_paths=None):
    config, _sources = load_run_config_with_sources(base_path, overlay_paths)
    return config


def validate_run_config(config):
    if "contract" in config:
        raise ConfigError("training_contract_removed")
    check_identity(config)
    export = config.get("export")
    if isinstance(export, dict):
        validate_sequence_export_policy(export)
    validator = jsonschema.Draft202012Validator(read_json(SCHEMA_PATH))
    error = next(validator.iter_errors(config), None)
    if error is not None:
        location = "/".join(str(part) for part in error.absolute_path) or "<root>"
        raise ConfigError(
            f"run_config_schema_invalid: {error.message} at {location}")
    reject_embedded_secrets(config)
    return True


def runtime_template(config):
    run = config.get("run") or {}
    if "gpu_enabled" not in run:
        raise ConfigError("gpu_enabled_must_be_explicit")
    cleaning = config.get("cleaning") or {}
    parameters = {}
    parameters.update(copy.deepcopy(cleaning.get("quality") or {}))
    parameters.update(copy.deepcopy(cleaning.get("duplicates") or {}))
    for key, value in (cleaning.get("segmentation") or {}).items():
        if key == "strategy":
            parameters["segmentation_strategy"] = copy.deepcopy(value)
        elif key == "detector":
            parameters["scene_detector"] = copy.deepcopy(value)
        else:
            parameters[key] = copy.deepcopy(value)
    models = config.get("models") or {}
    template = {
        "root": run["work_root"],
        "namespace": run["namespace"],
        "gpu_enabled": run["gpu_enabled"],
        "lineage_endpoint": run.get("lineage_endpoint", "http://127.0.0.1:15000"),
        "batch_limit": run.get("batch_limit", 16),
        "annotation_workers": run.get("annotation_workers", 1),
        "parameters": parameters,
        "trajectory": {"backend": models.get("trajectory_backend", "vipe")},
        "vipe": copy.deepcopy(models.get("vipe") or {}),
        "qwen": copy.deepcopy(models.get("qwen") or {}),
    }
    if "pi3" in models:
        template["pi3"] = copy.deepcopy(models["pi3"])
    return template


def export_config(config):
    policy = validate_sequence_export_policy(config.get("export") or {})
    return {"output_profile": config["profile"], **policy}


def run_paths(config):
    run = config.get("run") or {}

    def absolute(value, name):
        path = Path(value)
        if not path.is_absolute():
            raise ConfigError(name + "_must_be_absolute")
        return path

    paths = {"profile": config["profile"],
             "work_root": absolute(run["work_root"], "work_root"),
             "output_root": absolute(run["output_root"], "output_root")}
    inputs = []
    if "input_dir" in run:
        paths["input_dir"] = absolute(run["input_dir"], "input_dir")
        inputs.append(paths["input_dir"])
    if "video" in run:
        paths["videos"] = [absolute(video, "video_path") for video in run["video"]]
        inputs.extend(paths["videos"])
    work_root = paths["work_root"].resolve()
    output_root = paths["output_root"].resolve()
    if work_root.is_relative_to(output_root) or output_root.is_relative_to(work_root):
        raise ConfigError("work_root_output_root_overlap")
    if any(path.resolve().is_relative_to(work_root) for path in inputs):
        raise ConfigError("input_inside_work_root")
    return paths


def write_resolved_config(config, source_paths, work_root):
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    resolved_path = work_root / "run_config.resolved.json"
    atomic_json(resolved_path, config)
    resolved_sha256 = sha256(resolved_path)
    sources = [{"path": str(path), "sha256": sha256(path)} for path in source_paths]
    atomic_json(work_root / "run_config.sources.json",
                {"resolved_sha256": resolved_sha256, "sources": sources})
    return {"resolved": config, "resolved_sha256": resolved_sha256, "sources": sources}
