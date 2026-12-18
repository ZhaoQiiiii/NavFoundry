"""Validate RoboKit run configs and load overlay layers."""

import copy
import json
import os
import re

try:
    from .config_loader import ConfigError, merge_configs, read_config
except ImportError:  # pragma: no cover - executed as a plain script
    from config_loader import ConfigError, merge_configs, read_config

PROFILE = "robokit"
IDENTITY_KEYS = ("profile",)
RUN_KEYS = ("name", "detach", "tools", "log_dir")
SECRET_KEY = re.compile(
    r"(^|[_-])(api[_-]?key|token|password|secret|credential)([_-]|$)",
    re.IGNORECASE,
)
DEFAULT_TOOLS = ("gsplat", "lidar")
TOOL_PATH_FIELDS = {
    "gsplat": ("ply", "config"),
    "lidar": ("pcd", "config"),
    "sensorsim": ("pcd", "config"),
}
REQUIRED_TOOL_FIELDS = {
    "gsplat": (("gsplat", "ply"),),
    "lidar": (("lidar", "pcd"),),
    "sensorsim": (("sensorsim", "pcd"),),
}
SCHEMA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "run_config.schema.json")
SCHEMA_CACHE = None


def resolve_layer_paths(config, base_dir):
    """Resolve host-side relative paths against the declaring config's dir."""
    resolved = copy.deepcopy(config)

    def resolve(value):
        if isinstance(value, str) and value and not os.path.isabs(value):
            return os.path.normpath(os.path.join(base_dir, value))
        return value

    for key in ("log_dir",):
        if key in resolved:
            resolved[key] = resolve(resolved[key])
    run_section = resolved.get("run")
    if isinstance(run_section, dict) and "log_dir" in run_section:
        run_section["log_dir"] = resolve(run_section["log_dir"])

    for tool_name, fields in TOOL_PATH_FIELDS.items():
        section = resolved.get(tool_name)
        if not isinstance(section, dict):
            continue
        for field in fields:
            if field not in section:
                continue
            section[field] = resolve(section[field])
        overlays = section.get("overlays")
        if isinstance(overlays, list):
            section["overlays"] = [resolve(item) for item in overlays]
    return resolved


def enabled_tools(config):
    run_section = config.get("run")
    if isinstance(run_section, dict) and "tools" in run_section:
        tools = run_section.get("tools")
    else:
        tools = config.get("tools")
    if tools is None:
        return list(DEFAULT_TOOLS)
    return tools if isinstance(tools, list) else []


def check_identity(config):
    missing = [key for key in IDENTITY_KEYS if key not in config]
    if missing:
        raise ConfigError(
            "missing_config_identity: 缺少 %s；identity 必须写在 base 配置"
            "顶部:\nprofile: robokit"
            % ", ".join(missing))


def check_required_tool_fields(config):
    tools = enabled_tools(config)
    missing = []
    for tool in tools:
        for section_name, field in REQUIRED_TOOL_FIELDS.get(tool, ()):
            section = config.get(section_name)
            if not isinstance(section, dict) or not section.get(field):
                missing.append("%s.%s" % (section_name, field))
    if "sensorsim" in tools:
        section = config.get("sensorsim")
        if not isinstance(section, dict) or not (
                section.get("params") or section.get("config")):
            missing.append("sensorsim.params 或 sensorsim.config")
    if missing:
        raise ConfigError(
            "missing_required_fields: %s（启用 %s 时必填；请补全场景/配置"
            "文件路径）"
            % (", ".join(missing),
               ", ".join(tool for tool in tools
                         if tool in REQUIRED_TOOL_FIELDS)))


def load_schema():
    global SCHEMA_CACHE
    if SCHEMA_CACHE is None:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as handle:
            SCHEMA_CACHE = json.load(handle)
    return SCHEMA_CACHE


def find_secret_key(value, path=()):
    """Return the dotted path of the first secret-looking key, or None."""
    if isinstance(value, dict):
        for key, child in value.items():
            if SECRET_KEY.search(str(key)):
                return ".".join(path + (str(key),))
            found = find_secret_key(child, path + (str(key),))
            if found:
                return found
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found = find_secret_key(child, path + (str(index),))
            if found:
                return found
    return None


def validate_run_config(config):
    """Reject unknown fields, invalid values, and embedded secrets."""
    check_identity(config)
    if "run" in config and any(key in config for key in RUN_KEYS):
        raise ConfigError(
            "run_layout_conflict: use either top-level run fields or a run: "
            "mapping, not both")
    secret = find_secret_key(config)
    if secret:
        raise ConfigError("run_config_secret_rejected: %s" % secret)
    check_required_tool_fields(config)
    try:
        import jsonschema
    except ImportError:
        raise ConfigError("missing_dependency: jsonschema")

    validator = jsonschema.Draft202012Validator(load_schema())
    error = next(validator.iter_errors(config), None)
    if error is not None:
        location = ".".join(str(part) for part in error.absolute_path)
        raise ConfigError(
            "run_config_schema_invalid: %s at %s"
            % (error.message, location or "<root>"))


def strip_identity(layer, identity, source):
    """Remove matching identity fields from a variant; reject mutations."""
    for key in IDENTITY_KEYS:
        if key not in layer:
            continue
        if layer[key] != identity[key]:
            raise ConfigError(
                "overlay_identity_mutation: %s expected %r, got %r (%s)"
                % (key, identity[key], layer[key], source))
        layer.pop(key)


def load_config_chain(path, seen=None):
    """Load a config and its extends: chain; return merged, sources, identity."""
    absolute = os.path.abspath(os.fspath(path))
    if seen is None:
        seen = []
    if absolute in seen:
        raise ConfigError(
            "config_extends_cycle: %s" % " -> ".join(seen + [absolute]))
    data = read_config(absolute)
    extends = data.pop("extends", None)
    layer = resolve_layer_paths(data, os.path.dirname(absolute))
    if not extends:
        check_identity(layer)
        identity = {key: layer.get(key) for key in IDENTITY_KEYS}
        return layer, [absolute], identity
    if not isinstance(extends, str):
        raise ConfigError(
            "config_extends_invalid: %s: extends 必须是路径字符串" % absolute)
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
        strip_identity(layer, identity, absolute)
        overlays.append(layer)
        sources.append(absolute)
    merged = merge_configs(merged, overlays)
    validate_run_config(merged)
    return merged, sources


def load_run_config(base_path, overlay_paths=None):
    config, _sources = load_run_config_with_sources(base_path, overlay_paths)
    return config
