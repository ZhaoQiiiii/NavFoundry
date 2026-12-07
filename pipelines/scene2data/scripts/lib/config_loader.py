"""Load ZeroFoundry collection YAML configs and merge extends chains."""

import copy
import os

import yaml

IDENTITY_KEYS = ("profile",)


class ConfigError(ValueError):
    """A user-facing configuration error."""


class UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys."""


def construct_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ValueError("duplicate_config_key: %r" % (key,))
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)


def read_config(path):
    """Read one YAML file into a dict, rejecting bad or incomplete input."""
    path = os.fspath(path)
    if not path.endswith((".yaml", ".yml")):
        raise ConfigError("config_must_be_yaml: %s" % path)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.load(handle, Loader=UniqueKeyLoader)
    except OSError as error:
        raise ConfigError("config_not_found: %s: %s" % (path, error))
    except yaml.YAMLError as error:
        raise ConfigError("invalid_config_yaml: %s: %s" % (path, error))
    except ValueError as error:
        raise ConfigError(str(error))
    if not isinstance(data, dict):
        raise ConfigError("config_root_must_be_mapping: %s" % path)
    return data


def deep_merge(base, override):
    """Merge mappings recursively; lists and scalars replace the base value."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def merge_configs(base, overlays):
    """Apply overlay dicts in order, returning a new merged dict."""
    merged = copy.deepcopy(base)
    for overlay in overlays:
        merged = deep_merge(merged, overlay)
    return merged


def check_identity(config, source):
    missing = [key for key in IDENTITY_KEYS if key not in config]
    if missing:
        raise ConfigError(
            "missing_config_identity: 缺少 %s（%s）；identity 必须写在 base 配置"
            "顶部:\nprofile: zero-foundry-collection"
            % (", ".join(missing), source)
        )
    return {key: config[key] for key in IDENTITY_KEYS}


def strip_identity(layer, identity, source):
    """Remove matching identity fields from a child layer; reject mutations."""
    for key in IDENTITY_KEYS:
        if key not in layer:
            continue
        if layer[key] != identity[key]:
            raise ConfigError(
                "overlay_identity_mutation: %s expected %r, got %r (%s)"
                % (key, identity[key], layer[key], source)
            )
        layer.pop(key)


def load_config_chain(path, seen=None):
    """Load a config and its extends chain; return merged, sources, identity."""
    absolute = os.path.abspath(os.fspath(path))
    if seen is None:
        seen = []
    if absolute in seen:
        raise ConfigError(
            "config_extends_cycle: %s" % " -> ".join(seen + [absolute]))
    data = read_config(absolute)
    extends = data.pop("extends", None)
    if not extends:
        identity = check_identity(data, absolute)
        return data, [absolute], identity
    if not isinstance(extends, str):
        raise ConfigError(
            "config_extends_invalid: %s: extends 必须是路径字符串" % absolute)
    parent_path = os.path.abspath(
        os.path.join(os.path.dirname(absolute), extends))
    parent, sources, identity = load_config_chain(
        parent_path, seen + [absolute])
    strip_identity(data, identity, absolute)
    return merge_configs(parent, [data]), sources + [absolute], identity
