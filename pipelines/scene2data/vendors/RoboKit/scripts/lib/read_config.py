#!/usr/bin/env python3
"""Read a RoboKit run config and emit shell-safe assignments.

`scripts/run.sh` sources the output of this script with `eval`; every value is
quoted with shlex.quote. Relative paths resolve against the config file's
directory. Missing required inputs for an enabled tool are errors.
"""

import hashlib
import json
import os
import shlex
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_loader import ConfigError  # noqa: E402
from config_validate import load_run_config_with_sources  # noqa: E402
from sensor_backend import parse_backend, parse_device  # noqa: E402
from tool_config import (  # noqa: E402
    check_absolute_paths,
    resolve_tool_config,
    write_tool_config,
)

try:
    import yaml
except ImportError:  # pragma: no cover - environment check
    sys.exit("错误: 缺少 PyYAML；请安装 python3-yaml 或 pip install pyyaml")

ALLOWED_TOOLS = ("gsplat", "lidar", "sensorsim")
DEFAULT_TOOLS = ["gsplat", "lidar"]


def fail(message):
    print("错误: %s" % message, file=sys.stderr)
    sys.exit(2)


def warn(message):
    print("警告: %s" % message, file=sys.stderr)


def section(data, name):
    value = data.get(name)
    if value is None:
        return {}
    if not isinstance(value, dict):
        fail("%s 必须是映射" % name)
    return value


def text(value, field, required=False):
    if value is None:
        value = ""
    if not isinstance(value, str):
        fail("%s 必须是字符串" % field)
    if required and not value:
        fail("缺少必填字段: %s" % field)
    return value


def flag(value, field):
    if value is None:
        return False
    if not isinstance(value, bool):
        fail("%s 必须是 true/false" % field)
    return value


def number(value, field):
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail("%s 必须是数字" % field)
    return str(value)


def port_value(value, field):
    if value is None or value == "auto":
        return ""
    if isinstance(value, bool) or not isinstance(value, int):
        fail("%s 必须是 auto 或 1-65535 的整数" % field)
    if value < 1 or value > 65535:
        fail("%s 必须在 1-65535 之间: %r" % (field, value))
    return str(value)


def items(value, field):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        fail("%s 必须是字符串列表" % field)
    return value


def resolve_path(value, base):
    if not value:
        return ""
    return value if os.path.isabs(value) else os.path.normpath(os.path.join(base, value))


def load_sensor_mode(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except OSError as error:
        fail("无法读取 sensorsim.config %s: %s" % (path, error))
    except yaml.YAMLError as error:
        fail("sensorsim.config 不是合法 YAML: %s" % error)
    if not isinstance(data, dict):
        fail("sensorsim.config 顶层必须是映射")
    mode = data.get("mode")
    if mode not in ("lidar", "depth", "both"):
        fail("sensorsim.config mode 必须是 lidar/depth/both: %r" % (mode,))
    return mode


def backend_value(value, field):
    if value is None:
        return ""
    return parse_backend(value, field)


def device_value(value, field):
    if value is None:
        return ""
    return str(parse_device(value, field))


def emit(name, value):
    print("%s=%s" % (name, shlex.quote(value)))


def emit_list(name, values):
    print("%s=(%s)" % (name, " ".join(shlex.quote(v) for v in values)))


def emit_optional(name, value, field, converter=None):
    """Emit only when YAML has a value, so environment overrides survive."""
    if value is None:
        return
    emit(name, (converter or text)(value, field))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_resolved_config(config, source_paths, out_dir):
    """Write the merged config and each source's sha256 into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    resolved_path = os.path.join(out_dir, "run_config.resolved.json")
    with open(resolved_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True,
                  ensure_ascii=False)
        handle.write("\n")
    sources = [
        {"path": os.path.abspath(path), "sha256": sha256_file(path)}
        for path in source_paths
    ]
    sources_path = os.path.join(out_dir, "run_config.sources.json")
    with open(sources_path, "w", encoding="utf-8") as handle:
        json.dump({"sources": sources}, handle, indent=2, sort_keys=True,
                  ensure_ascii=False)
        handle.write("\n")


def parse_args(argv):
    config_path = None
    overlays = []
    resolved_out = None
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument in ("--overlay", "--resolved-out"):
            if index + 1 >= len(argv):
                fail("%s 需要参数" % argument)
            value = argv[index + 1]
            if argument == "--overlay":
                overlays.append(value)
            else:
                resolved_out = value
            index += 2
            continue
        if argument.startswith("-"):
            fail("未知参数 %s（只接受 CONFIG [--overlay FILE]... "
                 "[--resolved-out DIR]）" % argument)
        if config_path is not None:
            fail("多余的位置参数: %s" % argument)
        config_path = argument
        index += 1
    if config_path is None:
        fail("用法: read_config.py CONFIG [--overlay FILE]... "
             "[--resolved-out DIR]")
    return config_path, overlays, resolved_out


def run_fields(data):
    """Run-level fields may sit at top level (legacy) or under run:."""
    return data.get("run", data)


def materialize_params(section_data, name, resolved_dir):
    """Write an embedded params: block to <tool>.resolved.yaml."""
    params = section_data.get("params")
    if params is None:
        return None
    if not isinstance(params, dict):
        fail("%s.params 必须是映射" % name)
    if section_data.get("config"):
        fail("%s.params 与 %s.config 不能同时设置" % (name, name))
    if section_data.get("overlays"):
        fail("%s.params 不能与 %s.overlays 同时使用" % (name, name))
    try:
        check_absolute_paths(params)
    except ConfigError as error:
        fail(str(error))
    out_dir = resolved_dir or tempfile.mkdtemp(prefix="robokit-resolved-")
    return write_tool_config(params, out_dir, name)


def tool_config_path(section_data, name, base, resolved_dir):
    """Resolve a tool config, materializing params/overlays when present."""
    materialized = materialize_params(section_data, name, resolved_dir)
    if materialized:
        return materialized
    value = text(section_data.get("config"), "%s.config" % name)
    overlays = [resolve_path(path, base) for path in
                items(section_data.get("overlays"), "%s.overlays" % name)]
    if not overlays:
        return resolve_path(value, base)
    if not value:
        fail("%s.overlays 需要同时提供 %s.config" % (name, name))
    base_path = resolve_path(value, base)
    if not os.path.isfile(base_path):
        fail("%s.config 不是宿主文件，无法应用 overlays: %s"
             % (name, base_path))
    out_dir = resolved_dir or tempfile.mkdtemp(prefix="robokit-resolved-")
    return resolve_tool_config(base_path, overlays, out_dir, name)


def run():
    config_path, overlays, resolved_out = parse_args(sys.argv[1:])
    path = os.path.abspath(config_path)
    overlay_paths = [os.path.abspath(item) for item in overlays]
    try:
        data, config_sources = load_run_config_with_sources(
            path, overlay_paths)
    except ConfigError as error:
        fail(str(error))
    base = os.path.dirname(path)
    run_data = run_fields(data)

    log_dir = resolve_path(text(run_data.get("log_dir"), "log_dir"), base)
    resolved_dir = os.path.abspath(resolved_out) if resolved_out else log_dir

    tools_raw = run_data.get("tools", DEFAULT_TOOLS)
    tools = items(tools_raw, "tools")
    unknown = [t for t in tools if t not in ALLOWED_TOOLS]
    if unknown:
        fail("未知工具: %s（可选: %s）" % (", ".join(unknown), ", ".join(ALLOWED_TOOLS)))
    if not tools:
        fail("tools 为空，没有可启动的工具")

    container = section(data, "container")
    gsplat = section(data, "gsplat")
    lidar = section(data, "lidar")
    sensorsim = section(data, "sensorsim")

    if "lidar" in tools and items(lidar.get("extra_args"),
                                   "lidar.extra_args"):
        warn("lidar.extra_args 暂未接入容器入口，当前配置不生效")
    if "sensorsim" in tools and items(sensorsim.get("extra_args"),
                                      "sensorsim.extra_args"):
        warn("sensorsim.extra_args 暂未接入容器入口，当前配置不生效")
    if ("gsplat" in tools and "lidar" in tools
            and items(gsplat.get("extra_args"), "gsplat.extra_args")):
        warn("gsplat.extra_args 仅在 tools: [gsplat] 时生效；both 模式会忽略")

    gs_ply = text(gsplat.get("ply"), "gsplat.ply", required="gsplat" in tools)
    gs_config = tool_config_path(gsplat, "gsplat", base, resolved_dir)
    gs_odom = text(gsplat.get("odom_topic"), "gsplat.odom_topic")

    sm_pcd = text(sensorsim.get("pcd"), "sensorsim.pcd",
                  required="sensorsim" in tools)
    text(sensorsim.get("config"), "sensorsim.config")
    sm_config_path = tool_config_path(
        sensorsim, "sensorsim", base, resolved_dir)
    if "sensorsim" in tools and not sm_config_path:
        fail("sensorsim 需要 sensorsim.params 或 sensorsim.config")

    ld_pcd = text(lidar.get("pcd"), "lidar.pcd", required="lidar" in tools)
    ld_config = (tool_config_path(lidar, "lidar", base, resolved_dir)
                 or sm_config_path)
    ld_odom = text(lidar.get("odom_topic"), "lidar.odom_topic")
    ld_local = text(lidar.get("local_topic"), "lidar.local_topic")
    ld_global = text(lidar.get("global_topic"), "lidar.global_topic")
    ld_backend = backend_value(lidar.get("backend"), "lidar.backend")
    ld_device = device_value(lidar.get("cuda_device"), "lidar.cuda_device")
    sm_backend = backend_value(sensorsim.get("backend"), "sensorsim.backend")
    sm_device = device_value(sensorsim.get("cuda_device"),
                             "sensorsim.cuda_device")
    sm_mode = ""
    if "sensorsim" in tools:
        sm_mode = load_sensor_mode(sm_config_path)
        if "lidar" in tools and sm_mode in ("lidar", "both"):
            fail("tools 同时启用 lidar 与 sensorsim，且 sensorsim.mode=%s "
                 "会重复发布 /super/sim/cloud_registered" % sm_mode)

    image = (text(container.get("image"), "container.image")
             or os.environ.get("IMAGE") or "robokit:latest")
    emit("IMAGE", image)
    emit_optional("ROBOKIT_GPUS", container.get("gpus"), "container.gpus")
    emit_optional("ROBOKIT_NETWORK", container.get("network"),
                  "container.network")
    emit_optional("ROBOKIT_IPC", container.get("ipc"), "container.ipc")
    emit_optional("ROBOKIT_USER", container.get("user"), "container.user")

    extra_mounts = []
    for index, mount in enumerate(container.get("mounts") or []):
        if not isinstance(mount, dict):
            fail("container.mounts[%d] 必须是映射" % index)
        source = text(mount.get("source"),
                      "container.mounts[%d].source" % index, required=True)
        target = text(mount.get("target"),
                      "container.mounts[%d].target" % index, required=True)
        mode = text(mount.get("mode"),
                    "container.mounts[%d].mode" % index, required=True)
        if mode not in ("ro", "rw"):
            fail("container.mounts[%d].mode 必须是 ro/rw" % index)
        extra_mounts.append("%s:%s:%s" % (source, target, mode))
    emit_list("CFG_EXTRA_MOUNTS", extra_mounts)

    extra_env = container.get("extra_env") or {}
    if not isinstance(extra_env, dict):
        fail("container.extra_env 必须是映射")
    env_pairs = []
    for key, value in extra_env.items():
        if not isinstance(value, str):
            fail("container.extra_env.%s 必须是字符串" % key)
        env_pairs.append("%s=%s" % (key, value))
    emit_list("CFG_EXTRA_ENV", env_pairs)

    emit("CFG_NAME", text(run_data.get("name"), "name") or "robokit")
    emit("CFG_DETACH", "1" if flag(run_data.get("detach"), "detach") else "0")
    emit_list("CFG_TOOLS", tools)
    emit("CFG_LOG_DIR", log_dir)

    emit("CFG_GS_PLY", resolve_path(gs_ply, base))
    emit("CFG_GS_CONFIG", gs_config)
    emit("CFG_GS_ODOM_TOPIC", gs_odom)
    emit_optional("GSPLAT_HOST", gsplat.get("host"), "gsplat.host")
    emit_optional("GSPLAT_POSE_PORT", gsplat.get("pose_port"),
                  "gsplat.pose_port", port_value)
    emit_optional("GSPLAT_FRAME_PORT", gsplat.get("frame_port"),
                  "gsplat.frame_port", port_value)
    emit_list("CFG_GS_EXTRA_ARGS",
              items(gsplat.get("extra_args"), "gsplat.extra_args"))

    emit("CFG_LIDAR_PCD", resolve_path(ld_pcd, base))
    emit("CFG_LIDAR_CONFIG", ld_config)
    emit("CFG_LIDAR_ODOM_TOPIC", ld_odom)
    emit("CFG_LIDAR_LOCAL_TOPIC", ld_local)
    emit("CFG_LIDAR_GLOBAL_TOPIC", ld_global)
    emit("CFG_LIDAR_USE_XVFB", "1" if flag(lidar.get("use_xvfb"), "lidar.use_xvfb") else "0")
    emit("CFG_LIDAR_BACKEND", ld_backend)
    emit("CFG_LIDAR_CUDA_DEVICE", ld_device)
    emit_optional("LIDAR_HOST", lidar.get("host"), "lidar.host")
    emit_optional("LIDAR_POSE_PORT", lidar.get("pose_port"),
                  "lidar.pose_port", port_value)
    emit_optional("LIDAR_CLOUD_PORT", lidar.get("cloud_port"),
                  "lidar.cloud_port", port_value)
    emit_optional("LIDAR_FRAME_ID", lidar.get("frame_id"), "lidar.frame_id")
    emit_list("CFG_LIDAR_EXTRA_ARGS",
              items(lidar.get("extra_args"), "lidar.extra_args"))

    emit("CFG_SENSORSIM_PCD", resolve_path(sm_pcd, base))
    emit("CFG_SENSORSIM_CONFIG", sm_config_path)
    emit("CFG_SENSORSIM_MODE", sm_mode)
    emit("CFG_SENSORSIM_USE_XVFB",
         "1" if flag(sensorsim.get("use_xvfb"), "sensorsim.use_xvfb") else "0")
    emit("CFG_SENSORSIM_BACKEND", sm_backend)
    emit("CFG_SENSORSIM_CUDA_DEVICE", sm_device)
    emit_optional("SENSOR_HOST", sensorsim.get("host"), "sensorsim.host")
    emit_optional("SENSOR_POSE_PORT", sensorsim.get("pose_port"),
                  "sensorsim.pose_port", port_value)
    emit_optional("SENSOR_CLOUD_PORT", sensorsim.get("cloud_port"),
                  "sensorsim.cloud_port", port_value)
    emit_optional("SENSOR_DEPTH_PORT", sensorsim.get("depth_port"),
                  "sensorsim.depth_port", port_value)
    emit_list("CFG_SENSORSIM_EXTRA_ARGS",
              items(sensorsim.get("extra_args"), "sensorsim.extra_args"))

    if resolved_dir:
        try:
            write_resolved_config(data, config_sources, resolved_dir)
        except OSError as error:
            fail("无法写入 resolved 配置: %s" % error)


def main():
    try:
        run()
    except ConfigError as error:
        fail(str(error))
    except OSError as error:
        fail("配置文件读写失败: %s" % error)


if __name__ == "__main__":
    main()
