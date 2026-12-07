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
import time
from pathlib import Path

SCHEMA = "zero-foundry/group-manifest-v1"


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
    records = {entry.parent for entry in group_dir.rglob("data.csv") if entry.is_file()}
    return sorted(records, key=lambda p: _natural_key(p.relative_to(group_dir)))


def _line_count(path):
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return 0


def _file_role(rel_path):
    rel = Path(rel_path)
    name = rel.name
    parts = set(rel.parts)
    if name == "data.csv":
        return "data"
    if name == "target_points.csv":
        return "targets"
    if "videos" in parts:
        return "video"
    if "depth_images" in parts:
        return "depth"
    if "images" in parts:
        return "rgb"
    if name in ("saver_result.json", "README.txt"):
        return "metadata"
    return "other"


def validate_group(group_dir, expected_samples, group_id=None):
    errors = []
    records = record_dirs(group_dir)
    if len(records) != expected_samples:
        errors.append(f"sample count {len(records)} != expected {expected_samples}")

    for record in records:
        rel = record.relative_to(group_dir)
        if _line_count(record / "data.csv") < 2:
            errors.append(f"{rel}: data.csv has no data rows")
        if _line_count(record / "target_points.csv") < 2:
            errors.append(f"{rel}: target_points.csv has no targets")
        rgb = list((record / "images" / "front").glob("*.jpg")) if (record / "images" / "front").is_dir() else []
        depth = list((record / "depth_images" / "front").glob("*.png")) if (record / "depth_images" / "front").is_dir() else []
        video = record / "videos" / "camera0.mp4"
        if not rgb:
            errors.append(f"{rel}: missing rgb images")
        if not depth:
            errors.append(f"{rel}: missing depth images")
        if not video.is_file() or video.stat().st_size <= 0:
            errors.append(f"{rel}: missing or empty video")

        saver_file = record / "saver_result.json"
        if not saver_file.is_file():
            errors.append(f"{rel}: missing saver_result.json")
            continue
        try:
            saver = json.loads(saver_file.read_text(encoding="utf-8"))
        except ValueError:
            errors.append(f"{rel}: invalid saver_result.json")
            continue
        if saver.get("status") != "ok":
            errors.append(f"{rel}: saver status {saver.get('status')!r}")
            continue
        data_rows = _line_count(record / "data.csv") - 1
        if int(saver.get("images", -1)) != len(rgb):
            errors.append(f"{rel}: saver image count mismatch")
        if int(saver.get("depth_images", -1)) != len(depth):
            errors.append(f"{rel}: saver depth count mismatch")
        if int(saver.get("data_rows", -1)) != data_rows:
            errors.append(f"{rel}: saver data row mismatch")
        video_size = video.stat().st_size if video.is_file() else 0
        if int(saver.get("video_bytes", -1)) != video_size:
            errors.append(f"{rel}: saver video size mismatch")

    sample_group = group_id if group_id is not None else Path(group_dir).name
    samples = [
        {"sample_id": f"{sample_group}-{index:03d}", "record": str(record.relative_to(group_dir))}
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
