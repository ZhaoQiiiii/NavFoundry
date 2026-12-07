#!/usr/bin/env python3
"""组产物校验与组 Manifest 提交。

调度器是唯一提交者：只有完成记录存在且校验通过的组才写入
artifacts/<scene_key>/<group_id>/<attempt_id>/ 与
groups/<scene_key>/<group_id>/<attempt_id>.json。
"""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

TOOLS_ROOT = Path(__file__).resolve().parents[1]
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from data_collection.sample_summary import summarize_sample

SCHEMA = "zero-foundry/group-manifest-v1"
SAMPLE_MARKERS = {
    "state.npy", "quat.npy", "timestamps.npy", "meta.json",
    "saver_result.json",
}
ROLES = {
    "rgb.npy": "rgb",
    "depth.npy": "depth",
    "state.npy": "state",
    "quat.npy": "quat",
    "timestamps.npy": "timestamps",
    "meta.json": "metadata",
    "expert.npz": "expert",
    "recording.json": "metadata",
    "frames.jsonl": "metadata",
    "events.jsonl": "metadata",
    "saver_result.json": "metadata",
    "README.txt": "metadata",
}


class ManifestError(Exception):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _natural_key(rel_path):
    return [int(part) if part.isdigit() else part for part in Path(rel_path).parts]


def record_dirs(group_dir):
    group_dir = Path(group_dir)
    if not group_dir.is_dir():
        return []
    records = {
        path.parent for path in group_dir.rglob("*")
        if path.is_file() and path.name in SAMPLE_MARKERS
    }
    return sorted(records, key=lambda p: _natural_key(p.relative_to(group_dir)))


def _file_role(rel_path):
    return ROLES.get(Path(rel_path).name, "other")


def _flag(saver, key, default=True):
    value = saver.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _int_field(saver, key):
    value = saver.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return -1
    return value


def _closed_recording(record):
    path = record / "recording.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return isinstance(payload, dict) and payload.get("closed") is True


def validate_group(group_dir, expected_samples, group_id=None):
    errors = []
    records = record_dirs(group_dir)
    if len(records) != expected_samples:
        errors.append(
            f"sample count {len(records)} != expected {expected_samples}")

    for record in records:
        rel = record.relative_to(group_dir)
        summary = summarize_sample(record)
        if not summary["valid"]:
            for error in summary["errors"]:
                errors.append(f"{rel}: {error}")

        saver_file = record / "saver_result.json"
        if not saver_file.is_file():
            errors.append(f"{rel}: missing saver_result.json")
            continue
        try:
            saver = json.loads(saver_file.read_text(encoding="utf-8"))
        except ValueError:
            errors.append(f"{rel}: invalid saver_result.json")
            continue
        if not isinstance(saver, dict) or saver.get("status") != "ok":
            errors.append(f"{rel}: saver status {saver.get('status')!r}")
            continue

        frames = summary["frames"]
        if _int_field(saver, "frames") != frames:
            errors.append(f"{rel}: saver frame count mismatch")
        if _int_field(saver, "rgb_frames") != summary["rgb_frames"]:
            errors.append(f"{rel}: saver rgb count mismatch")
        if _int_field(saver, "depth_frames") != summary["depth_frames"]:
            errors.append(f"{rel}: saver depth count mismatch")

        record_color = _flag(
            saver, "record_color", default=summary["record_color"])
        record_depth = _flag(
            saver, "record_depth", default=summary["record_depth"])
        if not record_color and not record_depth:
            errors.append(f"{rel}: no capture modality enabled")
        if record_color and summary["rgb_frames"] != frames:
            errors.append(f"{rel}: missing rgb.npy for enabled color")
        if record_depth and summary["depth_frames"] != frames:
            errors.append(f"{rel}: missing depth.npy for enabled depth")

        wam_expected = _flag(
            saver, "wam_recording",
            default=(record / "recording.json").is_file())
        if wam_expected and not _closed_recording(record):
            errors.append(f"{rel}: WAM recording is not closed")

    sample_group = group_id if group_id is not None else Path(group_dir).name
    samples = [
        {"sample_id": f"{sample_group}-{index:03d}",
         "record": str(record.relative_to(group_dir))}
        for index, record in enumerate(records, start=1)
    ]
    return errors, samples


def _manifest_files(batch_dir, artifact_dir, group_id):
    batch_dir = Path(batch_dir)
    files = []
    for path in sorted(Path(artifact_dir).rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(artifact_dir)
        manifest_rel = path.relative_to(batch_dir).as_posix()
        files.append({
            "path": manifest_rel,
            "role": _file_role(rel),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return files


def verify_manifest(manifest_path):
    """重读组 Manifest 并复验每个文件的路径、大小与 SHA-256。"""
    manifest_path = Path(manifest_path)
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if payload.get("schema") != SCHEMA:
        return False
    batch_dir = manifest_path.resolve().parents[3]
    for entry in payload.get("files", []):
        path = batch_dir / entry.get("path", "")
        if not path.is_file():
            return False
        if path.stat().st_size != entry.get("size"):
            return False
        if sha256_file(path) != entry.get("sha256"):
            return False
    return True


def commit_group(batch_dir, scene_key, group_id, attempt_id, candidate_dir,
                 expected_samples, plan_sha256, batch_id=None):
    batch_dir = Path(batch_dir)
    candidate_dir = Path(candidate_dir)
    errors, samples = validate_group(candidate_dir, expected_samples, group_id=group_id)
    if errors:
        raise ManifestError("; ".join(errors))

    artifact_dir = batch_dir / "artifacts" / scene_key / group_id / attempt_id
    tmp_dir = artifact_dir.with_name(artifact_dir.name + ".tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    artifact_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(candidate_dir, tmp_dir)
    shutil.rmtree(artifact_dir, ignore_errors=True)
    os.replace(tmp_dir, artifact_dir)

    files = _manifest_files(batch_dir, artifact_dir, group_id)
    payload = {
        "schema": SCHEMA,
        "batch_id": batch_id if batch_id is not None else batch_dir.name,
        "scene_key": scene_key,
        "group_id": group_id,
        "attempt_id": attempt_id,
        "plan_sha256": plan_sha256,
        "sample_count": len(samples),
        "total_bytes": sum(entry["size"] for entry in files),
        "samples": samples,
        "files": files,
        "committed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    manifest_path = batch_dir / "groups" / scene_key / group_id / f"{attempt_id}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp_manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return payload
