#!/usr/bin/env python3
"""Load the collection YAML and launch a shell script with resolved config env."""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from collection_config import (  # noqa: E402
    ConfigError,
    config_variables,
    load_collection_config,
)

UTILS_ROOT = SCRIPT_DIR
RUNTIME_ROOT = os.path.dirname(UTILS_ROOT)
COLLECTION_ROOT = os.path.dirname(RUNTIME_ROOT)
CONFIG_DIR = COLLECTION_ROOT
REPO_ROOT = os.path.dirname(os.path.dirname(COLLECTION_ROOT))
SCRIPTS_ROOT = os.path.join(COLLECTION_ROOT, "scripts")
TOOLS_ROOT = os.path.join(COLLECTION_ROOT, "tools")
CONFIGS_ROOT = os.path.join(COLLECTION_ROOT, "configs")
REPO_MOUNT_TARGET = "/workspace/NavFoundry"
COLLECTION_VENV = "/opt/nav-foundry"
LOADED_ENV_NAME = "ZF_COLLECTION_CONFIG_LOADED"

RUNTIME_OVERRIDES = (
    "VISUALIZATION_MODE",
    "LIDAR_RENDER_ENABLED",
    "TARGET_SCENE_NAME",
    "RECORD_COLOR",
    "RECORD_DEPTH",
    "CAPTURE_FPS",
    "MAX_SCENES_NUM",
    "TARGET_TYPE",
    "TASK_GROUPS_NUM",
    "GSPLAT_PARAMS",
)


def _normalize(path):
    return os.path.realpath(os.path.abspath(path))


def resolve_config_path(environ):
    raw = environ.get("COLLECTION_CONFIG") or os.path.join(
        CONFIGS_ROOT, "base.yaml")
    return _normalize(raw)


def load_environment(environ=None):
    """Return the exported environment for the collection shell scripts."""
    source_env = os.environ if environ is None else environ
    config_path = resolve_config_path(source_env)
    configs_root = _normalize(CONFIGS_ROOT)
    within = None
    if config_path.startswith(configs_root + os.sep):
        within = configs_root
    config, _sources = load_collection_config(config_path, within=within)
    variables = config_variables(config)

    # Optional fields must not inherit caller values when absent from YAML.
    for name in RUNTIME_OVERRIDES:
        override = source_env.get(name, "")
        if override != "":
            variables[name] = override

    if variables.get("RECORD_DEPTH") not in ("True", "true", "1"):
        raise ConfigError("RECORD_DEPTH 只能为 True/true/1（深度是必需数据）")
    if variables.get("RECORD_COLOR") not in ("True", "true", "1"):
        raise ConfigError(
            "caption_requires_record_color: 自动 caption 始终启用，"
            "RECORD_COLOR 必须为 true")
    if not variables.get("DATA_OUTPUT_DIR"):
        variables["DATA_OUTPUT_DIR"] = os.path.join(COLLECTION_ROOT, "data")

    renderer = {
        "RENDERER_NETWORK": "nav-foundry-render",
        "RENDERER_SERVICE_CONTAINER": "nav-foundry-robokit-service",
        "RENDERER_LOG_DIR":
            os.path.join(COLLECTION_ROOT, "logs", "renderer-service"),
        "RENDERER_SERVICE_PORT": "8080",
        "RENDERER_SERVICE_MAX_SESSIONS": "2",
    }
    for name, default in renderer.items():
        variables[name] = source_env.get(name) or default
    variables["RENDERER_SERVICE_URL"] = source_env.get(
        "RENDERER_SERVICE_URL") or (
            "http://%s:%s" % (
                variables["RENDERER_SERVICE_CONTAINER"],
                variables["RENDERER_SERVICE_PORT"]))

    variables.update({
        "CONFIG_DIR": CONFIG_DIR,
        "REPO_ROOT": REPO_ROOT,
        "COLLECTION_ROOT": COLLECTION_ROOT,
        "SCRIPTS_ROOT": SCRIPTS_ROOT,
        "RUNTIME_ROOT": RUNTIME_ROOT,
        "TOOLS_ROOT": TOOLS_ROOT,
        "REPO_MOUNT_TARGET": REPO_MOUNT_TARGET,
        "COLLECTION_VENV": COLLECTION_VENV,
        "COLLECTION_CONFIG": config_path,
        "COLLECTION_PYTHON_BIN": sys.executable,
        LOADED_ENV_NAME: "1",
    })
    return variables, source_env


def exec_script(script, arguments):
    variables, source_env = load_environment(environ=os.environ.copy())
    env = dict(source_env)
    env.pop("TARGETS_NUM", None)
    env.update(variables)
    os.execvpe("bash", ["bash", script, *arguments], env)


def main(argv):
    if not argv or argv[0] != "exec" or len(argv) < 2:
        print("用法: config_entry.py exec SCRIPT [ARGS...]", file=sys.stderr)
        return 2
    script, arguments = argv[1], argv[2:]
    try:
        exec_script(script, arguments)
    except ConfigError as error:
        print("错误: %s" % error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
