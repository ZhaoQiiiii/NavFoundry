"""统一用户配置：读取、extends/overlay 合并、路径解析与严格 schema 校验。

加载机制对齐 RoboKit：
- `extends:` 相对声明它的文件解析，允许多层继承并检测循环；
- 每一层的相对路径先按该层所在目录转成绝对路径，再参与合并；
- map 深合并，list/scalar 整体替换；
- identity 字段（profile）只能在 base 中定义，overlay 重复相同值会被剥离，改值会被拒绝。
- 配置只接受统一的 `profile: nav-foundry`，不保留旧 schema/profile 兼容值。

机器生成的 manifest/receipt 仍用 JSON；这里只处理用户可编辑的 run 配置。
"""
import copy
import json
import os
from pathlib import Path

import jsonschema
import yaml

from video2data.core.shared.contracts import reject_embedded_secrets
from video2data.core.shared.contracts.export_policy import (
    DATA_FORMATS,
    DEFAULT_DATA_FORMAT,
    TRAINING_EXPORT_OPTIONS,
    ExportPolicyError,
    validate_sequence_export_policy as _validate_sequence_export_policy,
)
from video2data.core.shared.contracts.runtime_config import (
    REMOVED_FIELD_NAMES,
    ConfigError,
    reject_removed_config_fields,
)
from video2data.core.shared.storage.local import atomic_json, read_json, sha256

CONFIG_PROFILE = "nav-foundry"
CONFIG_PROFILES = frozenset({CONFIG_PROFILE})
SCHEMA_PATH = (Path(__file__).resolve().parents[1] / "shared" / "schemas"
               / "run_config.schema.json")
DEFAULT_CAPTION_VLM_CONFIG = str(
    Path(__file__).resolve().parents[4] / ".envs" / "caption_vlm.json")
IDENTITY_FIELDS = ("profile",)
PATH_FIELDS = {
    "vipe": ("executable", "python", "weights_manifest"),
}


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

    common = resolved.get("common")
    if isinstance(common, dict):
        run = common.get("run")
        if isinstance(run, dict):
            resolve_fields(run, ("work_root", "output_root"))
    register = resolved.get("register")
    if isinstance(register, dict):
        resolve_fields(register, ("input_dir",))
        videos = register.get("video")
        if isinstance(videos, list):
            register["video"] = [resolve(item) for item in videos]

    caption = resolved.get("caption")
    if isinstance(caption, dict):
        resolve_fields(caption, ("vlm_config",))

    vipe = resolved.get("vipe")
    resolve_fields(vipe, PATH_FIELDS["vipe"])
    if isinstance(vipe, dict):
        environment = vipe.get("environment")
        if isinstance(environment, dict):
            resolve_fields(environment, (
                "TORCH_HOME", "HF_HOME", "XDG_CACHE_HOME", "CUDA_HOME"))

    workflows = resolved.get("workflows")
    if isinstance(workflows, dict):
        video = workflows.get("video_to_review")
        if isinstance(video, dict):
            resolve_fields(video.get("runtime_overrides"), ("root",))
    return resolved


def validate_sequence_export_policy(policy):
    """Return a copy of the only supported export policy (sequence)."""
    try:
        return _validate_sequence_export_policy(policy)
    except ExportPolicyError as error:
        raise ConfigError(str(error)) from error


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
    reject_removed_config_fields(config)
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
    caption = config.get("caption")
    if isinstance(caption, dict) and "vlm_config" in caption:
        vlm_config = caption.get("vlm_config")
        if not isinstance(vlm_config, str) or not vlm_config.strip():
            raise ConfigError(
                "caption_vlm_config_required: caption.vlm_config 不能为空；"
                "请运行 scripts/setup_caption.sh")
    export_policy = validate_sequence_export_policy(
        config.get("export") or {})
    if not export_policy.get("export_color"):
        raise ConfigError("caption_requires_export_color")
    return True


def caption_config(config):
    """Return normalized mandatory caption settings."""
    caption = config.get("caption")
    if caption is None:
        return {"vlm_config": DEFAULT_CAPTION_VLM_CONFIG, "force": False}
    if not isinstance(caption, dict):
        raise ConfigError("caption_config_invalid")
    vlm_config = caption.get("vlm_config", DEFAULT_CAPTION_VLM_CONFIG)
    if not isinstance(vlm_config, str) or not vlm_config.strip():
        raise ConfigError(
            "caption_vlm_config_required: caption.vlm_config 不能为空；"
            "请运行 scripts/setup_caption.sh")
    force = caption.get("force", False)
    if not isinstance(force, bool):
        raise ConfigError("caption_config_invalid: force must be a boolean")
    return {"vlm_config": vlm_config, "force": force}


def runtime_template(config):
    common = config.get("common") or {}
    run = common.get("run") or {}
    if "gpu_enabled" not in run:
        raise ConfigError("gpu_enabled_must_be_explicit")
    parameters = {}
    parameters.update(copy.deepcopy(config.get("quality") or {}))
    for key, value in (config.get("analysis") or {}).items():
        if key == "strategy":
            parameters["segmentation_strategy"] = copy.deepcopy(value)
        elif key == "detector":
            parameters["scene_detector"] = copy.deepcopy(value)
        else:
            parameters[key] = copy.deepcopy(value)
    template = {
        "root": run["work_root"],
        "namespace": run["namespace"],
        "gpu_enabled": run["gpu_enabled"],
        "lineage_endpoint": run.get("lineage_endpoint", "http://127.0.0.1:15000"),
        "batch_limit": run.get("batch_limit", 16),
        "parameters": parameters,
        "vipe": copy.deepcopy(config.get("vipe") or {}),
    }
    return template


def export_config(config):
    policy = validate_sequence_export_policy(config.get("export") or {})
    return {"output_profile": config["profile"], **policy}


def run_paths(config):
    common = config.get("common") or {}
    run = common.get("run") or {}
    register = config.get("register") or {}

    def absolute(value, name):
        path = Path(value)
        if not path.is_absolute():
            raise ConfigError(name + "_must_be_absolute")
        return path

    paths = {"profile": config["profile"],
             "work_root": absolute(run["work_root"], "work_root"),
             "output_root": absolute(run["output_root"], "output_root")}
    inputs = []
    if "input_dir" in register:
        paths["input_dir"] = absolute(register["input_dir"], "input_dir")
        inputs.append(paths["input_dir"])
    if "video" in register:
        paths["videos"] = [absolute(video, "video_path") for video in register["video"]]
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
