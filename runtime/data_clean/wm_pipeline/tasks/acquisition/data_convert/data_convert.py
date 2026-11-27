#!/usr/bin/env python3
"""Dataset conversion entrypoint.

Steps:
1. Recursively extract archives under the raw input root.
2. Convert videos, image sequences, HDF5 sidecars, and MCAP streams.
3. Write jsonl rows with video_id, paths, type, data_source, data_type, and gt_version.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from wm_pipeline.tasks.acquisition.data_convert.conversion import (
    Converter,
    publish_staged_output,
    staged_work_root,
)

DATA_TYPES = frozenset({"locomotion", "manipulation"})
PATH_STYLES = frozenset({"absolute", "relative"})
REQUIRED_MODULE_ATTRS = ("dataset_name", "stage_output", "data_config")
REQUIRED_DATASET_KEYS = (
    "dataset_name",
    "input_root",
    "output_root",
    "jsonl_path",
    "method",
    "data_source",
    "data_type",
    "fps",
    "min_sequence_images",
    "path_style",
    "extract_archives",
    "copy_videos",
    "gt_version",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert raw dataset files to company jsonl.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a Python config file defining dataset_name and data_config.",
    )
    return parser.parse_args()


def load_config_module(config_path: str) -> ModuleType:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"config file does not exist: {path}")
    spec = importlib.util.spec_from_file_location("acquisition_data_config", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import config file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_config_value(
    config: Dict[str, Any], key: str, *, allow_empty: bool = False
) -> Any:
    if key not in config:
        raise ValueError(f"config is missing required key: {key}")
    value = config[key]
    if value == "" and not allow_empty:
        raise ValueError(f"config key must not be empty: {key}")
    return value


def validate_dataset_config(config: Dict[str, Any]) -> None:
    for key in REQUIRED_DATASET_KEYS:
        allow_empty = key == "gt_version"
        require_config_value(config, key, allow_empty=allow_empty)
    data_type = str(config["data_type"])
    if data_type not in DATA_TYPES:
        allowed = ", ".join(sorted(DATA_TYPES))
        raise ValueError(f"data_type must be one of: {allowed}")
    path_style = str(config["path_style"])
    if path_style not in PATH_STYLES:
        allowed = ", ".join(sorted(PATH_STYLES))
        raise ValueError(f"path_style must be one of: {allowed}")


def load_dataset_config(config_path: str) -> Tuple[str, Dict[str, Any], bool, Path | None]:
    module = load_config_module(config_path)
    for attr in REQUIRED_MODULE_ATTRS:
        if not hasattr(module, attr):
            raise ValueError(f"config file must define: {attr}")
    dataset_name = getattr(module, "dataset_name")
    if not isinstance(dataset_name, str) or not dataset_name:
        raise ValueError("config file must define a non-empty string: dataset_name")
    configs = getattr(module, "data_config")
    if not isinstance(configs, dict):
        raise ValueError("config file must define a dict: data_config")
    if dataset_name not in configs:
        available = ", ".join(sorted(str(key) for key in configs))
        raise KeyError(
            f"dataset_name '{dataset_name}' not found in data_config. Available: {available}"
        )
    config = dict(configs[dataset_name])
    configured_name = config.get("dataset_name", dataset_name)
    if configured_name != dataset_name:
        raise ValueError(
            f"dataset_name mismatch: selected '{dataset_name}', config has '{configured_name}'"
        )
    config["dataset_name"] = dataset_name
    validate_dataset_config(config)
    stage_output = bool(getattr(module, "stage_output"))
    tmp_root = None
    if stage_output:
        if not hasattr(module, "tmp_root"):
            raise ValueError("config file must define: tmp_root when stage_output is True")
        tmp_root = require_absolute_path(getattr(module, "tmp_root"), "tmp_root")
    return dataset_name, config, stage_output, tmp_root


def require_absolute_path(value: Any, key: str) -> Path:
    if value in (None, ""):
        raise ValueError(f"{key} is required and must be an absolute path")
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{key} must be an absolute path: {value}")
    return path.resolve()


def config_input_roots(config: Dict[str, Any]) -> List[Path]:
    roots = config.get("input_roots")
    if roots:
        if isinstance(roots, (str, Path)):
            raise ValueError("input_roots must be a list of absolute paths")
        return [require_absolute_path(p, "input_roots") for p in roots]
    root = require_config_value(config, "input_root")
    return [require_absolute_path(root, "input_root")]


def build_converter(
    args: argparse.Namespace,
) -> Tuple[Converter, Path, Path, Dict[str, Any]]:
    dataset_name, config, stage_output, tmp_root = load_dataset_config(args.config)
    method = str(require_config_value(config, "method"))
    data_source = str(require_config_value(config, "data_source"))
    data_type = str(require_config_value(config, "data_type"))
    gt_version = str(config["gt_version"])
    final_output_root = require_absolute_path(
        require_config_value(config, "output_root"), "output_root"
    )
    jsonl_path = require_absolute_path(
        require_config_value(config, "jsonl_path"), "jsonl_path"
    )
    if stage_output:
        if tmp_root is None:
            raise ValueError("tmp_root is required when stage_output is True")
        work_output_root = staged_work_root(tmp_root, dataset_name)
    else:
        work_output_root = final_output_root
    path_style = str(require_config_value(config, "path_style"))
    converter = Converter(
        input_roots=config_input_roots(config),
        output_root=work_output_root,
        fps=float(require_config_value(config, "fps")),
        min_sequence_images=int(require_config_value(config, "min_sequence_images")),
        extract_archives=bool(require_config_value(config, "extract_archives")),
        copy_videos=bool(require_config_value(config, "copy_videos")),
        path_style=path_style,
        data_source=data_source,
        data_type=data_type,
        gt_version=gt_version,
        method=method,
    )
    run_info = {
        "config": str(Path(args.config).expanduser().resolve()),
        "dataset_name": dataset_name,
        "method": method,
        "data_source": data_source,
        "data_type": data_type,
        "gt_version": gt_version,
        "output_root": str(final_output_root),
        "work_root": str(work_output_root),
        "stage_output": stage_output,
        "tmp_root": str(tmp_root) if tmp_root is not None else "",
        "jsonl_path": str(jsonl_path),
    }
    return converter, final_output_root, jsonl_path, run_info


def write_jsonl(rows, jsonl_path: Path) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(row.to_json() + "\n")


def main() -> int:
    args = parse_args()
    converter, final_output_root, jsonl_path, run_info = build_converter(args)
    rows = converter.run()
    if run_info["stage_output"]:
        rows = publish_staged_output(converter.output_root, final_output_root, rows)
    write_jsonl(rows, jsonl_path)
    print(json.dumps({**run_info, "rows": len(rows)}, ensure_ascii=False))
    print(f"wrote {len(rows)} rows to {jsonl_path.resolve()}")
    if converter.warnings:
        print("warnings:")
        for warning in converter.warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
