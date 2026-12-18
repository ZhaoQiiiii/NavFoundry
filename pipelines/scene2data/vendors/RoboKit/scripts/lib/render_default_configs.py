#!/usr/bin/env python3
"""Write standalone tool YAMLs from a run config's embedded params blocks.

Usage:
    render_default_configs.py CONFIG OUT_DIR [--tool gsplat|sensorsim ...]

Used by scripts/build.sh (image defaults) and the standalone tool launchers.
"""

import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_validate import load_run_config  # noqa: E402

TOOLS = ("gsplat", "sensorsim")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("out_dir")
    parser.add_argument("--tool", action="append", choices=TOOLS)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_run_config(args.config)
    tools = args.tool or list(TOOLS)
    os.makedirs(args.out_dir, exist_ok=True)
    written = 0
    for tool in tools:
        section = config.get(tool) or {}
        params = section.get("params")
        if params is None:
            continue
        path = os.path.join(args.out_dir, "%s.yaml" % tool)
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(params, handle, sort_keys=False,
                           allow_unicode=True)
        written += 1
    if not written:
        sys.exit("错误: 配置中没有可生成的工具 params: %s" % args.config)


if __name__ == "__main__":
    main()
