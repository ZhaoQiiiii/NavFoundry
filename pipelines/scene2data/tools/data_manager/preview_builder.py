#!/usr/bin/env python3
"""Build the dataset-level manifest consumed by the single-file preview HTML."""

import argparse
import html
import json
import os
import sys
from pathlib import Path

TOOLS_ROOT = Path(__file__).resolve().parents[1]
DATA_MANAGER = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
for path in (REPO_ROOT, TOOLS_ROOT / "data_collection", DATA_MANAGER):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from records_generator import build_records  # noqa: E402
from shared.sequence_export import (  # noqa: E402
    DATASET_INDEX_SCHEMA,
    build_index,
)

SCHEMA = DATASET_INDEX_SCHEMA
TEMPLATE_PATH = Path(__file__).with_name("preview_template.html")


def read_json(path, default):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return payload if isinstance(payload, dict) else default


def scene_status(records, states):
    collections = states.get("collections")
    if not isinstance(collections, dict):
        collections = {}
    point = collections.get("point")
    if isinstance(point, dict) and isinstance(point.get("status"), str):
        return point["status"]
    for key in sorted(collections):
        item = collections[key]
        if isinstance(item, dict) and isinstance(item.get("status"), str):
            return item["status"]

    total = int(records.get("target_count", 0) or 0)
    published = int(records.get("published_count", 0) or 0)
    if total == 0:
        return "empty"
    if published == total:
        return "finished"
    if published == 0:
        return "failed"
    return "partial"


def sample_entry(scene_dir, record):
    path = record.get("path")
    if not isinstance(path, str):
        path = ""
    rgb_frames = int(record.get("rgb_frames", 0) or 0)
    has_rgb = rgb_frames > 0 or bool(path) and (
        scene_dir / path / "rgb.npy").is_file()
    exit_code = record.get("exit_code")
    return {
        "group_id": str(record.get("group_id")),
        "target_index": int(record.get("target_index", 0) or 0),
        "path": path,
        "status": str(record.get("status", "invalid")),
        "published": bool(record.get("published")),
        "frames": int(record.get("frames", 0) or 0),
        "depth_frames": int(record.get("depth_frames", 0) or 0),
        "rgb_frames": rgb_frames,
        "has_rgb": has_rgb,
        "exit_code": (exit_code
                      if isinstance(exit_code, int)
                      and not isinstance(exit_code, bool) else None),
    }


def scene_3dgs(dataset_dir, source_dir, scene_name):
    if source_dir is None:
        return None
    source_scene = Path(source_dir) / scene_name
    for candidate in (
        source_scene / "3dgs.ply",
        source_scene / "output" / "3dgs.ply",
    ):
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return os.path.relpath(candidate, dataset_dir)
        except OSError:
            continue
    return None


def build_manifest(dataset_dir, source_dir=None):
    dataset_dir = Path(dataset_dir)
    source_dir = Path(source_dir) if source_dir is not None else None
    sources = []
    sequences = []
    for scene_dir in sorted(
            (entry for entry in dataset_dir.iterdir() if entry.is_dir()),
            key=lambda entry: entry.name):
        records = build_records(scene_dir)
        states = read_json(scene_dir / "states.json", {})
        collections = states.get("collections")
        if not isinstance(collections, dict):
            collections = {}
        samples = [
            sample_entry(scene_dir, record)
            for record in records.get("samples", [])
        ]
        sources.append({
            "source_id": scene_dir.name,
            "name": scene_dir.name,
            "status": scene_status(records, states),
            "collections": collections,
            "3dgs": scene_3dgs(dataset_dir, source_dir, scene_dir.name),
            "samples": samples,
        })
        for record in records.get("samples", []):
            if not record.get("published"):
                continue
            payload = read_json(
                scene_dir / record["path"] / "record.json", {})
            record_sequence_id = record["sequence_id"]
            sequences.append({
                "sequence_id": "%s/%s" % (scene_dir.name,
                                          record_sequence_id),
                "record_sequence_id": record_sequence_id,
                "source_id": scene_dir.name,
                "relative_path": "%s/%s" % (scene_dir.name, record["path"]),
                "frames": payload.get("frames"),
                "record_color": payload.get("record_color"),
                "group_id": record["group_id"],
                "target_index": record["target_index"],
                "status": "ok",
                "published": True,
            })
    return build_index(
        producer="scene2data",
        dataset_id=dataset_dir.name,
        sources=sources,
        sequences=sequences,
    )


def render_html(manifest, template_text, title):
    manifest_json = json.dumps(
        manifest, ensure_ascii=False, separators=(",", ":"))
    manifest_json = manifest_json.replace("</", "<\\/")
    return (template_text
            .replace("__TITLE__", html.escape(title))
            .replace("__MANIFEST__", manifest_json))


def write_preview_file(manifest, output, template_path=None,
                       title="Scene2Data Preview"):
    output = Path(output)
    template_path = Path(template_path) if template_path else TEMPLATE_PATH
    template_text = template_path.read_text(encoding="utf-8")
    payload = render_html(manifest, template_text, title)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, output)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return output


def write_preview(dataset_dir, output, source_dir=None, template_path=None,
                  title="Scene2Data Preview"):
    manifest = build_manifest(dataset_dir, source_dir)
    return write_preview_file(
        manifest, output, template_path=template_path, title=title)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate the single-file dataset preview HTML.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--title", default="Scene2Data Preview")
    args = parser.parse_args(argv)

    if not args.dataset_dir.is_dir():
        print("[Preview] 错误: 数据集目录不存在: %s" % args.dataset_dir,
              file=sys.stderr)
        return 2
    output = write_preview(
        args.dataset_dir,
        args.output,
        source_dir=args.source_dir,
        template_path=args.template,
        title=args.title,
    )
    print("[Preview] 已生成: %s (%d bytes)" % (output, output.stat().st_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
