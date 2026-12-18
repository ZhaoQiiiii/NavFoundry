"""Load RoboKit YAML configs and merge overlay layers.

This module owns the low-level config primitives shared by the run-config
schema validator and the tool-level overlay loader.
"""

import copy
import os

import yaml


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
