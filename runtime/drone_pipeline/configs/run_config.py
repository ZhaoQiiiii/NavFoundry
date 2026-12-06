"""统一用户配置：唯一键 YAML 读取、base + overlay 深合并与严格 schema 校验。

机器生成的 manifest/receipt 仍用 JSON；这里只处理用户可编辑的 run 配置。
合并语义固定为 map 深合并、list/scalar 整体替换，且不修改输入。
"""
import copy
from pathlib import Path

import jsonschema
import yaml

from common.contracts import reject_embedded_secrets
from common.storage.local import atomic_json, read_json, sha256

CONFIG_SCHEMA_VERSION = "zerofoundry-managed-run-v1"
CONTRACT = {"depth_shape": [96, 160], "depth_normalization_meters": 20, "state_goal_dim": 25,
            "frame_offsets_seconds": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
            "training_eligible": False}
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "run_config.schema.json"
IDENTITY_FIELDS = ("schema_version", "profile", "contract")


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
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            config = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
        except yaml.YAMLError as error:
            raise ValueError("invalid_config_yaml") from error
    elif suffix == ".json":
        config = read_json(path)
    else:
        raise ValueError("unsupported_config_format")
    if not isinstance(config, dict):
        raise ValueError("config_root_must_be_mapping")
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


def load_run_config(base_path, overlay_paths=None):
    base = read_config(base_path)
    identity = {field: copy.deepcopy(base.get(field)) for field in IDENTITY_FIELDS}
    overlays = [read_config(path) for path in (overlay_paths or [])]
    config = merge_configs(base, overlays)
    if any(config.get(field) != identity[field] for field in IDENTITY_FIELDS):
        raise ValueError("overlay_identity_mutation")
    validate_run_config(config)
    return config


def validate_run_config(config):
    if "contract" in config and config["contract"] != CONTRACT:
        raise ValueError("fixed_contract_not_configurable")
    if config.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise ValueError("run_config_schema_invalid: schema_version must be " + CONFIG_SCHEMA_VERSION)
    validator = jsonschema.Draft202012Validator(read_json(SCHEMA_PATH))
    error = next(validator.iter_errors(config), None)
    if error is not None:
        location = "/".join(str(part) for part in error.absolute_path) or "<root>"
        raise ValueError(f"run_config_schema_invalid: {error.message} at {location}")
    reject_embedded_secrets(config)
    return True


def runtime_template(config):
    run = config.get("run") or {}
    if "gpu_enabled" not in run:
        raise ValueError("gpu_enabled_must_be_explicit")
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
    return {"output_profile": config["profile"], **config.get("export", {})}


def run_paths(config):
    run = config.get("run") or {}

    def absolute(value, name):
        path = Path(value)
        if not path.is_absolute():
            raise ValueError(name + "_must_be_absolute")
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
        raise ValueError("work_root_output_root_overlap")
    if any(path.resolve().is_relative_to(work_root) for path in inputs):
        raise ValueError("input_inside_work_root")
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
