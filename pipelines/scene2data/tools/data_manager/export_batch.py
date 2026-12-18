#!/usr/bin/env python3
"""Export a Scene2Data batch directory as dataset.json + review.html."""

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_MANAGER = Path(__file__).resolve().parent
for path in (REPO_ROOT, DATA_MANAGER):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from preview_builder import (  # noqa: E402
    PREVIEW_3DGS_DIR,
    find_scene_3dgs,
    remove_legacy_preview,
    safe_preview_3dgs_stem,
    write_preview_file,
)
from shared.sequence_export import (  # noqa: E402
    REVIEW_PAGE_FILENAME,
    build_index,
    write_index_atomic,
)

BATCH_MANIFEST_PATH = Path("manifests") / "batch-v1.json"
BATCH_PLAN_PATH = Path("batch_plan.json")
STATUS_MAP = {"complete": "finished", "partial": "partial"}


def read_json_object(path, code):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("%s: %s" % (code, exc)) from None
    if not isinstance(payload, dict):
        raise ValueError("%s: expected object" % code)
    return payload


def preview_status(batch_status):
    return STATUS_MAP.get(batch_status, "failed")


def nonnegative_int(value):
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def record_relative_dir(sample):
    record = sample.get("record")
    if not isinstance(record, str) or not record:
        raise ValueError("batch_group_sample_invalid: missing record path")
    if "\\" in record or record.startswith("/"):
        raise ValueError("batch_group_sample_path_invalid: " + record)
    path = Path(record)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("batch_group_sample_path_invalid: " + record)
    directory = path.parent if path.name == "record.json" else path
    text = directory.as_posix()
    return "" if text == "." else text


def target_index_for(record, record_dir):
    value = record.get("target_index")
    if (isinstance(value, int) and not isinstance(value, bool)
            and value > 0):
        return value
    if record_dir:
        name = Path(record_dir).name
        if name.isdigit() and int(name) > 0:
            return int(name)
    return 0


def batch_sample(record, group_id, record_dir, artifact_dir):
    frames = nonnegative_int(record.get("frames"))
    rgb_frames = nonnegative_int(record.get("rgb_frames"))
    exit_code_value = record.get("exit_code")
    exit_code = (exit_code_value
                 if isinstance(exit_code_value, int)
                 and not isinstance(exit_code_value, bool) else None)
    status = record.get("status")
    if not isinstance(status, str):
        status = "invalid"
    has_rgb = rgb_frames > 0 or (
        (artifact_dir / record_dir / "rgb.npy").is_file()
        if record_dir else (artifact_dir / "rgb.npy").is_file())
    published = status == "ok" and exit_code == 0
    sample_path = group_id + ("/" + record_dir if record_dir else "")
    return {
        "group_id": str(group_id),
        "target_index": target_index_for(record, record_dir),
        "path": sample_path,
        "status": status,
        "published": published,
        "frames": frames,
        "depth_frames": nonnegative_int(record.get("depth_frames")),
        "rgb_frames": rgb_frames,
        "has_rgb": has_rgb,
        "exit_code": exit_code,
        "record": record,
    }


def prepare_batch_3dgs_links(batch_dir):
    batch_dir = Path(batch_dir)
    plan_path = batch_dir / BATCH_PLAN_PATH
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(plan, dict) or not isinstance(plan.get("scenes"), list):
        return {}
    target_dir = batch_dir / PREVIEW_3DGS_DIR
    links = {}
    for scene in plan["scenes"]:
        if not isinstance(scene, dict):
            continue
        scene_key = scene.get("scene_key")
        scene_dir = scene.get("scene_dir")
        if not isinstance(scene_key, str) or not scene_key:
            continue
        if not isinstance(scene_dir, str) or not scene_dir:
            continue
        source = find_scene_3dgs(Path(scene_dir))
        if source is None:
            continue
        safe_name = safe_preview_3dgs_stem(scene_key)
        if safe_name in ("", ".", ".."):
            continue
        link_path = target_dir / (safe_name + ".ply")
        relative = os.path.relpath(
            source.resolve(), target_dir.resolve())
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            if link_path.is_symlink() or link_path.exists():
                link_path.unlink()
            os.symlink(relative, link_path)
        except OSError:
            continue
        links[scene_key] = "%s/%s" % (PREVIEW_3DGS_DIR, link_path.name)
    return links


def build_batch_index(batch_dir, *, preview_3dgs=None):
    batch_dir = Path(batch_dir)
    preview_3dgs = preview_3dgs or {}
    manifest_path = batch_dir / BATCH_MANIFEST_PATH
    if not manifest_path.is_file():
        raise ValueError("batch_manifest_missing: %s" % manifest_path)
    manifest = read_json_object(manifest_path, "batch_manifest_invalid")
    scenes = manifest.get("scenes")
    if not isinstance(scenes, list):
        raise ValueError("batch_manifest_invalid: scenes must be a list")

    sources = []
    sequences = []
    for scene in scenes:
        if not isinstance(scene, dict):
            raise ValueError("batch_manifest_invalid: scene must be an object")
        scene_key = scene.get("scene_key")
        if not isinstance(scene_key, str) or not scene_key.strip():
            raise ValueError("batch_manifest_invalid: scene_key missing")
        batch_status = scene.get("status")
        if not isinstance(batch_status, str):
            batch_status = "pending"
        scene_name = scene.get("scene_name")
        if not isinstance(scene_name, str) or not scene_name:
            scene_name = scene_key
        groups = scene.get("groups") or []
        if not isinstance(groups, list):
            raise ValueError("batch_manifest_invalid: groups must be a list")
        samples = []
        for group in groups:
            if not isinstance(group, dict):
                raise ValueError(
                    "batch_manifest_invalid: group must be an object")
            group_id = group.get("group_id")
            if not isinstance(group_id, str) or not group_id:
                group_id = str(group_id)
            if not group_id:
                raise ValueError(
                    "batch_manifest_invalid: group_id missing")
            manifest_rel = group.get("manifest")
            if not isinstance(manifest_rel, str) or not manifest_rel:
                raise ValueError(
                    "batch_manifest_invalid: group manifest missing")
            group_manifest_path = batch_dir / manifest_rel
            group_payload = read_json_object(
                group_manifest_path, "batch_group_manifest_invalid")
            group_samples = group_payload.get("samples") or []
            if not isinstance(group_samples, list):
                raise ValueError(
                    "batch_group_manifest_invalid: samples must be a list")
            artifact_dir = batch_dir / "artifacts" / scene_key / group_id
            for raw_sample in group_samples:
                if not isinstance(raw_sample, dict):
                    raise ValueError(
                        "batch_group_manifest_invalid: sample must be an object")
                record_dir = record_relative_dir(raw_sample)
                record_path = (artifact_dir / record_dir / "record.json"
                               if record_dir
                               else artifact_dir / "record.json")
                record = read_json_object(
                    record_path, "batch_record_invalid")
                sample = batch_sample(
                    record, group_id, record_dir, artifact_dir)
                record = sample.pop("record")
                samples.append(sample)
                if not sample["published"]:
                    continue
                record_sequence_id = record.get("sequence_id")
                if (not isinstance(record_sequence_id, str)
                        or not record_sequence_id.strip()):
                    raise ValueError(
                        "batch_record_invalid: sequence_id missing")
                relative_path = "artifacts/%s/%s" % (scene_key, group_id)
                if record_dir:
                    relative_path += "/" + record_dir
                sequences.append({
                    "sequence_id": "%s/%s" % (scene_key, record_sequence_id),
                    "record_sequence_id": record_sequence_id,
                    "source_id": scene_key,
                    "relative_path": relative_path,
                    "frames": record.get("frames"),
                    "record_color": record.get("record_color"),
                    "group_id": group_id,
                    "target_index": sample["target_index"],
                    "status": "ok",
                    "published": True,
                })
        sources.append({
            "source_id": scene_key,
            "name": scene_name,
            "batch_status": batch_status,
            "status": preview_status(batch_status),
            "collections": {},
            "base_path": "artifacts/" + scene_key,
            "3dgs": preview_3dgs.get(scene_key),
            "samples": samples,
        })

    return build_index(
        producer="scene2data",
        dataset_id=batch_dir.name,
        sources=sources,
        sequences=sequences,
    )


def export_batch_dataset(batch_dir, *, template_path=None,
                         title="Scene2Data Batch Preview"):
    batch_dir = Path(batch_dir)
    if not batch_dir.is_dir():
        raise ValueError("batch_directory_missing: %s" % batch_dir)
    preview_3dgs = prepare_batch_3dgs_links(batch_dir)
    index = build_batch_index(batch_dir, preview_3dgs=preview_3dgs)
    index_path = write_index_atomic(batch_dir, index)
    preview_path = write_preview_file(
        index, batch_dir / REVIEW_PAGE_FILENAME,
        template_path=template_path, title=title, dataset_dir=batch_dir)
    remove_legacy_preview(batch_dir)
    return {
        "batch_dir": str(batch_dir),
        "index": str(index_path),
        "preview": str(preview_path),
        "counts": index["counts"],
    }
