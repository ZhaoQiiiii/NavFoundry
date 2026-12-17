#!/usr/bin/env python3
"""Build the dataset-level manifest consumed by the single-file preview HTML."""

import argparse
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
    REVIEW_DECISIONS_SCHEMA,
    REVIEW_PAGE_SCHEMA,
    REVIEW_TEMPLATE_PATH,
    build_index,
    render_review_page,
)

SCHEMA = DATASET_INDEX_SCHEMA
TEMPLATE_PATH = REVIEW_TEMPLATE_PATH
LOADER_SCRIPT_PATH = Path(__file__).with_name("preview_loader.js")
PREVIEW_3DGS_SCRIPT_PATH = Path(__file__).with_name("preview_3dgs.js")
PAGE_TEXT = {
    "search_placeholder": "搜索场景名称",
    "source_default_title": "请选择场景",
    "source_empty": "请选择左侧场景",
    "generated_panel_title": "采集数据",
    "rgb_placeholder": "未选择样本",
    "depth_placeholder": "未选择样本",
    "trajectory_placeholder": "选择样本后显示当前样本 3D 轨迹",
    "original_panel_title": "3DGS 场景",
    "original_placeholder": "当前场景没有可用的 3DGS 场景",
    "original_unavailable": "当前场景没有可用的 3DGS 场景",
    "source_viewer_unavailable": "3DGS 渲染器不可用",
    "review_panel_title": "人工复核",
    "decision_keep_sub": "保留样本",
    "decision_pending_sub": "稍后决定",
    "decision_reject_sub": "删除样本",
    "no_media": "当前样本没有可用的 RGB / 深度预览",
    "no_trajectory": "该样本没有可展示的 3D 轨迹",
    "sequence_empty": "该场景没有可展示的样本",
    "sequence_prefix": "样本 ",
    "batch_start": "开始处理",
    "batch_done": "已处理",
    "review_progress_prefix": "已标记 ",
    "unpublished_sequence": "当前样本未发布",
    "loading": "加载中…",
    "load_failed": "加载失败",
    "no_rgb": "未采集彩色图",
    "rgb_unavailable": "彩色图不可用",
    "loader_unavailable": "预览加载器不可用",
    "fact_status": "状态",
    "fact_samples": "样本",
    "fact_published": "已发布",
    "fact_frames": "帧数",
}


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


def sampled_indices(np, count, limit=512):
    if count <= 0 or limit <= 0:
        return []
    if count <= limit:
        return list(range(count))
    return sorted(set(int(round(value))
                      for value in np.linspace(0, count - 1, limit)))


def sequence_trajectory_summary(dataset_dir, relative_path, limit=512):
    if dataset_dir is None:
        return None
    try:
        import numpy as np
        folder = Path(dataset_dir) / relative_path
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            if "p" not in data.files:
                return None
            positions = np.asarray(data["p"], dtype=np.float64)
            quaternions = (np.asarray(data["q"], dtype=np.float64)
                           if "q" in data.files else None)
        timestamps = np.asarray(np.load(folder / "timestamps.npy"),
                                dtype=np.float64)
    except Exception:
        return None
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) \
            or not np.isfinite(positions).all():
        return None
    indices = sampled_indices(np, len(positions), limit)
    points = [[round(float(value), 5) for value in positions[index]]
              for index in indices]
    rotations = None
    if isinstance(quaternions, np.ndarray) and quaternions.ndim == 2 \
            and quaternions.shape[1] == 4 \
            and len(quaternions) == len(positions) \
            and np.isfinite(quaternions).all():
        rotations = [[round(float(value), 6) for value in quaternions[index]]
                     for index in indices]
    velocities = np.zeros((len(positions), 3), dtype=np.float64)
    if timestamps.shape == (len(positions),) \
            and np.isfinite(timestamps).all() \
            and len(positions) > 1 and np.all(np.diff(timestamps) > 0):
        steps = (np.diff(positions, axis=0)
                 / np.diff(timestamps)[:, None])
        if len(steps) == 1:
            velocities[:] = steps[0]
        else:
            velocities[0] = steps[0]
            velocities[-1] = steps[-1]
            velocities[1:-1] = (steps[:-1] + steps[1:]) * 0.5
    display_velocities = [
        [round(float(value), 4) for value in velocities[index]]
        for index in indices
    ]
    return {
        "positions": points,
        "velocities": display_velocities,
        "quaternions": rotations,
    }


def source_notes(source):
    notes = []
    collections = source.get("collections")
    if not isinstance(collections, dict):
        return notes
    for kind in sorted(collections):
        item = collections[kind]
        if not isinstance(item, dict):
            continue
        exit_code = item.get("exit_code")
        if isinstance(exit_code, int) and not isinstance(exit_code, bool) \
                and exit_code != 0:
            notes.append("%s exit %d" % (kind, exit_code))
        for failure in item.get("failed_targets") or []:
            if isinstance(failure, dict):
                reason = failure.get("reason", "unknown")
                target = failure.get("target")
                if isinstance(target, dict):
                    notes.append("%s: %s (%.2f, %.2f, %.2f)" % (
                        kind, reason,
                        float(target.get("x", 0) or 0),
                        float(target.get("y", 0) or 0),
                        float(target.get("z", 0) or 0)))
                else:
                    notes.append("%s: %s" % (kind, reason))
    return notes


def build_review_data(manifest, dataset_dir=None):
    manifest = manifest or {}
    dataset_dir = Path(dataset_dir) if dataset_dir is not None else None
    sources_payload = []
    for source in manifest.get("sources", []):
        if not isinstance(source, dict):
            continue
        source_id = str(source.get("source_id") or source.get("name") or "")
        name = source.get("name") or source_id
        rows = [
            row for row in manifest.get("sequences", [])
            if isinstance(row, dict) and row.get("source_id") == source_id
        ]
        sequence_map = {
            row.get("relative_path"): row for row in rows
            if isinstance(row.get("relative_path"), str)
        }
        samples = source.get("samples")
        if not isinstance(samples, list):
            samples = None
        sequences_payload = []
        if samples is not None:
            for sample in samples:
                if not isinstance(sample, dict):
                    continue
                sample_path = sample.get("path")
                if not isinstance(sample_path, str):
                    sample_path = ""
                base_path = source.get("base_path")
                relative = ("%s/%s" % (base_path, sample_path)
                            if base_path else "%s/%s" % (source_id, sample_path))
                matched = sequence_map.get(relative)
                published = bool(sample.get("published"))
                frames = sample.get("frames")
                if not frames and matched is not None:
                    frames = matched.get("frames", 0)
                record_color = (
                    bool(matched.get("record_color")) if matched is not None
                    else bool(sample.get("has_rgb")))
                trajectory = (sequence_trajectory_summary(dataset_dir, relative)
                              if published else None)
                group_id = sample.get("group_id")
                target_index = sample.get("target_index")
                sequences_payload.append({
                    "sequence_id": (matched["sequence_id"]
                                    if matched is not None
                                    else "%s/%s" % (source_id, sample_path)),
                    "frames": int(frames or 0),
                    "record_color": record_color,
                    "media": None,
                    "trajectory": trajectory,
                    "fetch_base": relative if published else None,
                    "has_rgb": bool(sample.get("has_rgb")) or record_color,
                    "status": str(sample.get("status", "unknown")),
                    "published": published,
                    "reviewable": matched is not None,
                    "label": "G%s/T%s" % (group_id, target_index),
                    "group_id": str(group_id),
                    "target_index": target_index,
                })
        else:
            for matched in rows:
                relative = matched.get("relative_path", "")
                sequences_payload.append({
                    "sequence_id": matched.get("sequence_id", ""),
                    "frames": int(matched.get("frames", 0) or 0),
                    "record_color": bool(matched.get("record_color")),
                    "media": None,
                    "trajectory": sequence_trajectory_summary(
                        dataset_dir, relative),
                    "fetch_base": relative,
                    "has_rgb": bool(matched.get("record_color")),
                    "status": "ok",
                    "published": True,
                    "reviewable": True,
                    "label": str(matched.get("sequence_id", "")).rsplit("/", 1)[-1],
                    "group_id": str(matched.get("group_id", "")),
                    "target_index": matched.get("target_index"),
                })
        published_count = sum(
            1 for item in sequences_payload if item.get("published"))
        total_frames = sum(int(item.get("frames") or 0)
                           for item in sequences_payload)
        sources_payload.append({
            "video_id": source_id,
            "source_id": source_id,
            "name": name,
            "subtitle": str(source.get("status", "unknown")),
            "split": None,
            "metadata": {},
            "facts": [
                [PAGE_TEXT["fact_status"], str(source.get("status", "unknown"))],
                [PAGE_TEXT["fact_samples"], str(len(sequences_payload))],
                [PAGE_TEXT["fact_published"], str(published_count)],
                [PAGE_TEXT["fact_frames"], str(total_frames)],
            ],
            "notes": source_notes(source),
            "original_video": None,
            "3dgs": (source.get("3dgs")
                     if isinstance(source.get("3dgs"), str) else None),
            "sequences": sequences_payload,
        })
    return {
        "schema": REVIEW_PAGE_SCHEMA,
        "producer": "scene2data",
        "dataset_id": manifest.get("dataset_id", ""),
        "decisions_schema": REVIEW_DECISIONS_SCHEMA,
        "sources": sources_payload,
    }


def render_html(manifest, template_text, title, *, dataset_dir=None):
    review_data = build_review_data(manifest, dataset_dir)
    loader_script = "<script>\n" + LOADER_SCRIPT_PATH.read_text(
        encoding="utf-8") + "\n</script>"
    viewer_script = "<script>\n" + PREVIEW_3DGS_SCRIPT_PATH.read_text(
        encoding="utf-8") + "\n</script>"
    return render_review_page(
        template_text, review_data, title=title, text=PAGE_TEXT,
        pipeline_script=loader_script + "\n" + viewer_script)


def write_preview_file(manifest, output, template_path=None,
                       title="Scene2Data Preview", dataset_dir=None):
    output = Path(output)
    root = Path(dataset_dir) if dataset_dir is not None else output.parent
    template_path = Path(template_path) if template_path else TEMPLATE_PATH
    template_text = template_path.read_text(encoding="utf-8")
    payload = render_html(manifest, template_text, title, dataset_dir=root)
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
        manifest, output, template_path=template_path, title=title,
        dataset_dir=dataset_dir)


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
