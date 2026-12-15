#!/usr/bin/env python3
"""Copy a grouped scene into the flat formal layout (dry-run by default).

The source scene is never modified: published samples are copied into a scene
staging directory, their records gain canonical identity, arrays are verified
by SHA-256, derived records are rebuilt, then the scene is renamed into the new
output root. Unpublished residue stays in the source and is reported as skipped.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

TOOLS_ROOT = Path(__file__).resolve().parents[1]
DATA_COLLECTION = TOOLS_ROOT / "data_collection"
DATA_MANAGER = TOOLS_ROOT / "data_manager"
for path in (DATA_COLLECTION, DATA_MANAGER):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from preview_builder import write_preview  # noqa: E402
from records_generator import build_records, write_records  # noqa: E402
from sample_layout import list_scene_samples, scene_sequence_name  # noqa: E402
from sample_summary import SampleAccessError, require_published  # noqa: E402

ARRAY_FILENAMES = {"depth.npy", "trajectory.npz", "timestamps.npy",
                   "rgb.npy"}
PREVIEW_COMMAND = (
    "python3 tools/data_manager/preview_builder.py --dataset-dir %s "
    "--output %s")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def walk_files(root):
    return sorted(path for path in Path(root).rglob("*") if path.is_file())


def roots_overlap(first, second):
    first = first.resolve()
    second = second.resolve()
    return (first == second or first in second.parents
            or second in first.parents)


def quota_values(expected_groups, targets_per_group):
    values = []
    for name, value in (("expected_groups", expected_groups),
                        ("targets_per_group", targets_per_group)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("invalid_quota: " + name)
        values.append(value)
    return values


def copy_sample(source, destination, group_id, target_index):
    """Copy one published sample, verify every hash and canonicalize identity."""
    try:
        require_published(source)
    except SampleAccessError as error:
        raise ValueError("sample_not_published: " + str(error)) from error
    source_hashes = {
        path.relative_to(source).as_posix(): file_sha256(path)
        for path in walk_files(source)}
    shutil.copytree(source, destination)
    for relative, digest in source_hashes.items():
        if file_sha256(destination / relative) != digest:
            raise ValueError("array_hash_mismatch: " + relative)
    record_path = destination / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["group_id"] = group_id
    record["target_index"] = target_index
    record["sequence_id"] = destination.name
    temp = destination / "record.json.tmp"
    temp.write_text(json.dumps(record, sort_keys=True, ensure_ascii=False) +
                    "\n", encoding="utf-8")
    os.replace(temp, record_path)
    try:
        require_published(destination)
    except SampleAccessError as error:
        raise ValueError("staging_not_published: " + str(error)) from error
    return sum(1 for relative in source_hashes
               if Path(relative).name in ARRAY_FILENAMES)


def quota_met(published, expected_groups, targets_per_group):
    counts = {}
    for row, _name in published:
        counts[row["group_id"]] = counts.get(row["group_id"], 0) + 1
    return len(counts) == expected_groups \
        and all(count >= targets_per_group for count in counts.values())


def write_target_states(staging, source_scene, quota_met):
    source = Path(source_scene) / "states.json"
    if not source.is_file():
        return
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        shutil.copyfile(source, staging / "states.json")
        return
    if not quota_met:
        for entry in (payload.get("collections") or {}).values():
            if isinstance(entry, dict) and entry.get("status") == "finished":
                entry["status"] = "partial"
                entry["exit_code"] = 1
    target = staging / "states.json"
    temp = staging / "states.json.tmp"
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    os.replace(temp, target)


def migrate_scene_layout(scene_dir, output_root, *, apply=False,
                         expected_groups=None, targets_per_group=None):
    """Return a migration plan, or copy the scene when ``apply`` is true."""
    scene_dir = Path(scene_dir)
    if apply:
        if output_root is None:
            raise ValueError("output_root_required_for_apply")
        if expected_groups is None or targets_per_group is None:
            raise ValueError("quota_required_for_apply")
        expected_groups, targets_per_group = quota_values(
            expected_groups, targets_per_group)
        if roots_overlap(scene_dir, output_root):
            raise ValueError("output_root_overlaps_source")

    destination = None
    if output_root is not None:
        destination = (Path(output_root) / scene_dir.parent.name
                       / scene_dir.name)
    result = {
        "mode": "apply" if apply else "dry-run",
        "source": str(scene_dir),
        "destination": str(destination) if destination is not None else None,
        "planned": [],
        "skipped": [],
        "conflicts": [],
        "errors": [],
        "array_hashes_verified": 0,
    }
    published = []
    for row in list_scene_samples(scene_dir):
        if not row["published"]:
            result["skipped"].append({
                "path": str(row["directory"]),
                "problem": row["problem"],
            })
            continue
        name = scene_sequence_name(row["group_id"], row["target_index"])
        entry = {
            "source": str(row["directory"]),
            "group_id": row["group_id"],
            "target_index": row["target_index"],
        }
        if destination is not None:
            entry["destination"] = str(destination / name)
        result["planned"].append(entry)
        published.append((row, name))
    if not apply:
        return result

    if destination.exists():
        raise ValueError("target_exists: " + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / (".staging-" + uuid.uuid4().hex)
    verified = 0
    try:
        for row, name in published:
            verified += copy_sample(row["directory"], staging / name,
                                    row["group_id"], row["target_index"])
        met = quota_met(published, expected_groups, targets_per_group)
        write_target_states(staging, scene_dir, met)
        records = build_records(staging)
        records["scene"] = destination.name
        records["dataset"] = scene_dir.parent.name
        write_records(staging, records)
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    result["array_hashes_verified"] = verified

    index_path = destination.parent / "index.html"
    try:
        write_preview(destination.parent, index_path)
    except Exception as error:
        result["preview_error"] = (
            "preview_rebuild_failed: %s; rerun: "
            + PREVIEW_COMMAND % (destination.parent, index_path)) % error
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Copy a grouped scene into the flat formal layout.")
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--expected-groups", type=int)
    parser.add_argument("--targets-per-group", type=int)
    args = parser.parse_args(argv)
    try:
        result = migrate_scene_layout(
            args.scene_dir, args.output_root, apply=args.apply,
            expected_groups=args.expected_groups,
            targets_per_group=args.targets_per_group)
    except (ValueError, OSError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
