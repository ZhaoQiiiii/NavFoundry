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

from sample_layout import list_scene_samples  # noqa: E402

SCHEMA = "zero-foundry/scene-records-v2"


def build_records(scene_dir):
    scene_dir = Path(scene_dir)
    entries = []
    published_records = []
    for row in list_scene_samples(scene_dir):
        record = row["record"]
        relative = row["directory"].relative_to(scene_dir).as_posix()
        if record is None:
            status = ("missing" if row["problem"] == "missing_record"
                      else "invalid")
        else:
            status = record.get("status") or row["problem"] or "invalid"
        entry = {
            "sequence_id": row["sequence_id"],
            "group_id": row["group_id"],
            "target_index": row["target_index"],
            "path": relative,
            "record": relative + "/record.json",
            "published": row["published"],
            "status": status,
        }
        if record is not None:
            for key in ("frames", "rgb_frames", "depth_frames", "exit_code"):
                value = record.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    entry[key] = value
        entries.append(entry)
        if row["published"]:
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
