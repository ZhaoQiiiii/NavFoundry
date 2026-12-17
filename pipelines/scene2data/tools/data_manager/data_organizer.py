#!/usr/bin/env python3
"""Archive collected samples into flat formal sequences or batch group directories.

Formal scenes use one flat directory per sequence (``g001_t001``);
batch scene work directories keep their internal ``<group>/<target>`` layout.
Flat archives copy into a sibling staging directory, validate the sample and
its identity, then rename; an existing target is never overwritten.
"""

import argparse
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

TOOLS_ROOT = Path(__file__).resolve().parents[1]
DATA_COLLECTION = TOOLS_ROOT / "data_collection"
if str(DATA_COLLECTION) not in sys.path:
    sys.path.insert(0, str(DATA_COLLECTION))

from sample_layout import canonical_group_id, scene_sequence_name  # noqa: E402
from sample_summary import (  # noqa: E402
    SampleAccessError,
    require_published,
)

SEQUENCE_SCHEMA = "zero-foundry/sequence"


def source_folders(source_dir):
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        return []
    return sorted(
        (entry for entry in source_dir.iterdir()
         if entry.is_dir() and entry.name.isdigit()),
        key=lambda entry: int(entry.name))


def read_record(directory):
    try:
        payload = json.loads(
            (Path(directory) / "record.json").read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError("record_missing: " + str(directory)) from error
    except ValueError as error:
        raise ValueError("record_invalid: " + str(directory)) from error
    if not isinstance(payload, dict) or payload.get("schema") != SEQUENCE_SCHEMA:
        raise ValueError("record_invalid: " + str(directory))
    return payload


def flat_identity(source, group_id, start_index):
    record = read_record(source)
    target = record.get("target_index")
    if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
        raise ValueError("record_target_index_invalid: " + str(source))
    if target < start_index:
        raise ValueError("record_target_before_start_index: " + str(source))
    declared_group = canonical_group_id(record.get("group_id"))
    if declared_group != group_id:
        raise ValueError("record_group_mismatch: " + str(source))
    expected_id = scene_sequence_name(group_id, target)
    if record.get("sequence_id") != expected_id:
        raise ValueError("record_sequence_id_mismatch: " + str(source))
    return target, expected_id


def copy_published_sample(source, staging):
    try:
        require_published(source)
    except SampleAccessError as error:
        raise ValueError("sample_not_published: " + str(error)) from error
    shutil.copytree(source, staging)
    try:
        require_published(staging)
    except SampleAccessError as error:
        raise ValueError("staging_not_published: " + str(error)) from error


def archive_flat(source_dir, target_dir, group_id, start_index):
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    paths, seen_targets = [], set()
    for source in source_folders(source_dir):
        target_index, sequence_id = flat_identity(
            source, group_id, start_index)
        if target_index in seen_targets:
            raise ValueError("duplicate_target_index: %d" % target_index)
        seen_targets.add(target_index)
        target = target_dir / sequence_id
        if target.exists():
            raise ValueError("target_exists: " + str(target))
        staging = target_dir / (".staging-" + uuid.uuid4().hex)
        try:
            copy_published_sample(source, staging)
            if target.exists():
                raise ValueError("target_exists: " + str(target))
            staging.rename(target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        paths.append(target)
    return paths


def archive_grouped(source_dir, target_dir, group_id, start_index):
    group_dir = Path(target_dir) / group_id
    group_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for offset, source in enumerate(source_folders(source_dir)):
        target = group_dir / str(start_index + offset)
        if target.exists():
            raise ValueError("target_exists: " + str(target))
        shutil.copytree(source, target)
        paths.append(target)
    return paths


def archive_samples(source_dir, target_dir, *, group_id,
                    start_index=1, layout="flat"):
    """Archive samples and return the published target paths."""
    if layout not in {"flat", "grouped"}:
        raise ValueError("invalid_layout: %r" % (layout,))
    if isinstance(start_index, bool) or not isinstance(start_index, int) \
            or start_index < 1:
        raise ValueError("invalid_start_index")
    canonical_group = canonical_group_id(group_id)
    if layout == "flat":
        return archive_flat(source_dir, target_dir, canonical_group,
                            start_index)
    return archive_grouped(source_dir, target_dir, canonical_group,
                           start_index)


def next_group_name(target_dir):
    last = 0
    target_dir = Path(target_dir)
    if target_dir.is_dir():
        for entry in target_dir.iterdir():
            if entry.is_dir() and entry.name.isdigit():
                last = max(last, int(entry.name))
    return str(last + 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="采集数据目录归档工具")
    parser.add_argument("--source-dir", required=True, help="源数据目录")
    parser.add_argument("--target-dir", required=True, help="目标存储目录")
    parser.add_argument("--target-name", default=None,
                        help="显式指定本次归档的组号")
    parser.add_argument(
        "--start-index", type=int, default=1,
        help="目标目录起始编号；续采时从已有目标之后继续")
    parser.add_argument(
        "--layout", choices=("flat", "grouped"), default="grouped",
        help="flat=正式场景的并列序列目录；grouped=批次内部组目录")
    args = parser.parse_args(argv)
    if args.start_index < 1:
        parser.error("--start-index 必须为正整数")

    target_dir = Path(args.target_dir)
    group_id = args.target_name or next_group_name(target_dir)
    paths = archive_samples(
        args.source_dir, target_dir, group_id=group_id,
        start_index=args.start_index, layout=args.layout)
    print(f"[Data Organizer] 归档完成: {len(paths)} 个文件夹")
    for path in paths:
        print(path)
    print(f"[Data Organizer] 原始文件在: {args.source_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
