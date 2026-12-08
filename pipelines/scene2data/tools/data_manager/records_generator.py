#!/usr/bin/env python3
"""Build a derived scene-level records index from per-sample record.json files."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

TOOLS_ROOT = Path(__file__).resolve().parents[1]
DATA_COLLECTION = TOOLS_ROOT / "data_collection"
if str(DATA_COLLECTION) not in sys.path:
    sys.path.insert(0, str(DATA_COLLECTION))

from sample_summary import SAMPLE_SCHEMA  # noqa: E402

SCHEMA = "zero-foundry/scene-records-v1"


def numeric_dirs(path):
    return sorted(
        [entry for entry in Path(path).iterdir()
         if entry.is_dir() and entry.name.isdigit()],
        key=lambda entry: int(entry.name),
    )


def read_record(target_dir):
    path = target_dir / "record.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError):
        return None, "invalid"
    if not isinstance(payload, dict):
        return None, "invalid"
    return payload, None


def record_is_published(record):
    if record is None:
        return False
    exit_code = record.get("exit_code")
    return (
        record.get("schema") == SAMPLE_SCHEMA
        and record.get("status") == "ok"
        and not isinstance(exit_code, bool)
        and exit_code == 0
    )


def build_target_entry(group_dir, target_dir, scene_dir, record, problem):
    entry = {
        "group_id": group_dir.name,
        "target_index": int(target_dir.name),
        "record": str((target_dir / "record.json").relative_to(scene_dir)),
        "published": record_is_published(record),
        "status": (record or {}).get("status", problem or "invalid"),
    }
    if record is not None:
        for key in ("frames", "rgb_frames", "depth_frames", "exit_code"):
            value = record.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                entry[key] = value
    return entry


def build_records(scene_dir):
    scene_dir = Path(scene_dir)
    entries = []
    published_records = []
    for group_dir in numeric_dirs(scene_dir):
        for target_dir in numeric_dirs(group_dir):
            record, problem = read_record(target_dir)
            entries.append(build_target_entry(
                group_dir, target_dir, scene_dir, record, problem))
            if record_is_published(record):
                published_records.append(record)

    first = published_records[0] if published_records else None
    return {
        "schema": SCHEMA,
        "derived": True,
        "dataset": scene_dir.parent.name,
        "scene": scene_dir.name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "target_count": len(entries),
        "published_count": len(published_records),
        "config": first.get("config") if first else None,
        "target_type": first.get("target_type") if first else None,
        "v_cmd_mps": first.get("v_cmd_mps") if first else None,
        "renderer": first.get("renderer") if first else None,
        "simulator": first.get("simulator") if first else None,
        "samples": entries,
    }


def write_records(scene_dir, payload):
    scene_dir = Path(scene_dir)
    output = scene_dir / "records.json"
    tmp = scene_dir / "records.json.tmp"
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.scene_dir.is_dir():
        print("[Records] 错误: 场景目录不存在: %s" % args.scene_dir,
              file=sys.stderr)
        return 2
    payload = build_records(args.scene_dir)
    output = write_records(args.scene_dir, payload)
    print("[Records] 已生成: %s (published %d/%d)"
          % (output, payload["published_count"], payload["target_count"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
