#!/usr/bin/env python3
"""Read the collection YAML and emit shell-safe export lines."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collection_config import ConfigError, emit_shell, load_collection_config  # noqa: E402


def parse_args(argv):
    path = None
    within = None
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--within":
            if index + 1 >= len(argv):
                print("--within 需要目录参数", file=sys.stderr)
                return None, None
            within = argv[index + 1]
            index += 2
            continue
        if argument.startswith("-"):
            print("未知参数: %s" % argument, file=sys.stderr)
            return None, None
        if path is not None:
            print("多余的位置参数: %s" % argument, file=sys.stderr)
            return None, None
        path = argument
        index += 1
    if path is None:
        print("用法: read_config.py CONFIG [--within DIR]", file=sys.stderr)
    return path, within


def main(argv):
    path, within = parse_args(argv)
    if path is None:
        return 2
    try:
        config, _sources = load_collection_config(path, within=within)
    except ConfigError as error:
        print("错误: %s" % error, file=sys.stderr)
        return 2
    for line in emit_shell(config):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
