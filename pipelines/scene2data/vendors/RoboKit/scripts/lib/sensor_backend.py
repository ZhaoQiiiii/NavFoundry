#!/usr/bin/env python3
"""Resolve SensorSim backend settings from YAML + CLI and emit shell values.

Priority: explicit CLI flag > config `compute.backend/device_id` > defaults
(auto / 0).  The same parser is used by the host launchers, the unified
dispatcher and the standalone SensorSim entry so the priority cannot drift.

Usage:
    sensor_backend.py CONFIG [--backend auto|cuda|cpu]
                      [--cuda-device ID] [--prefix SENSOR]
"""

import argparse
import sys

try:
    import yaml
except ImportError:  # pragma: no cover - environment check
    sys.exit("错误: 缺少 PyYAML；请安装 python3-yaml 或 pip install pyyaml")

BACKENDS = ("auto", "cuda", "cpu")
MODES = ("lidar", "depth", "both")
MAX_DEVICE = 2147483647


def fail(message):
    print("错误: %s" % message, file=sys.stderr)
    sys.exit(2)


def parse_backend(value, field):
    if value is None:
        return "auto"
    if not isinstance(value, str) or value not in BACKENDS:
        fail("%s 必须是 auto/cuda/cpu: %r" % (field, value))
    return value


def parse_device(value, field):
    if value is None:
        return 0
    if isinstance(value, bool):
        fail("%s 必须是非负整数: %r" % (field, value))
    if isinstance(value, str):
        if not value or not value.isdigit():
            fail("%s 必须是非负整数: %r" % (field, value))
        number = int(value)
    elif isinstance(value, int):
        number = value
    else:
        fail("%s 必须是非负整数: %r" % (field, value))
    if number < 0 or number > MAX_DEVICE:
        fail("%s 必须是非负 32 位整数: %r" % (field, value))
    return number


def load_config(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except OSError as error:
        fail("无法读取配置 %s: %s" % (path, error))
    except yaml.YAMLError as error:
        fail("配置不是合法 YAML: %s" % error)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        fail("配置顶层必须是映射: %s" % path)
    compute = data.get("compute")
    if compute is None:
        compute = {}
    if not isinstance(compute, dict):
        fail("compute 必须是映射: %s" % path)
    mode = data.get("mode", "lidar")
    if mode not in MODES:
        fail("mode 必须是 lidar/depth/both: %r" % (mode,))
    return compute, mode


def resolve(config_path, backend=None, device=None):
    compute, mode = load_config(config_path)
    resolved_backend = parse_backend(
        backend if backend is not None else compute.get("backend"),
        "backend")
    resolved_device = parse_device(
        device if device is not None else compute.get("device_id"),
        "device_id")
    return resolved_backend, resolved_device, mode


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    parser.add_argument("--backend", default=None)
    parser.add_argument("--cuda-device", default=None)
    parser.add_argument("--prefix", default="SENSOR")
    args = parser.parse_args()

    backend, device, mode = resolve(args.config, args.backend,
                                    args.cuda_device)
    prefix = args.prefix.strip() or "SENSOR"
    needs_gpu = 0 if backend == "cpu" else 1
    print("%s_BACKEND=%s" % (prefix, backend))
    print("%s_CUDA_DEVICE=%d" % (prefix, device))
    print("%s_NEEDS_GPU=%d" % (prefix, needs_gpu))
    print("SENSORSIM_MODE=%s" % mode)


if __name__ == "__main__":
    main()
