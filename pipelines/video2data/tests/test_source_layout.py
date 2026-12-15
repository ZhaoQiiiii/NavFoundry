"""Source-level v2 paths, layout resolution and package contracts."""

import json
from pathlib import Path

import pytest

from video2data.common.storage.local import digest, read_json
from video2data.tasks.conversion.dataset_export.sequence_bundle_contract import (
    SEQUENCE_BUNDLE_SCHEMA_VERSION_V2,
    SEQUENCE_INDEX_SCHEMA_VERSION_V2,
    build_sequence_dataset_identity,
    build_sequence_identity,
    resolve_sequence_layout,
    source_directory,
    source_sequence_path,
    validate_sequence_bundle_manifest,
    validate_sequence_index,
)
from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
    verify_sequence_dataset,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHORT = "c" * 24
FIXTURE = Path(__file__).with_name("fixtures") / "sequence_v1"


def source_row(video_id=SHA_A, counts=None, **overrides):
    row = {
        "video_id": video_id,
        "sha256": video_id,
        "aliases": ["a.mp4"],
        "split": "train",
        "source_path": "video_%s/source.json" % video_id,
        "review_path": "video_%s/review/index.html" % video_id,
        "reports": {
            "summary": "video_%s/reports/summary.json" % video_id,
            "stages": ["video_%s/reports/stages/vipe.json" % video_id],
        },
        "status": "succeeded",
        "counts": counts or {"sequences": 1, "frames": 3},
    }
    row.update(overrides)
    return row


def sequence_row(video_id=SHA_A, relative_path=None, frames=3):
    relative = relative_path or "video_%s/sequence_%s" % (video_id, SHORT)
    return {
        "sequence_id": "sequence_" + SHORT,
        "video_id": video_id,
        "relative_path": relative,
        "source_frame_range": [4, 4 + frames],
        "analysis_window_id": "window_1",
        "coordinate_domain": "domain_1",
        "split": "train",
        "frames": frames,
        "scale_status": "predicted_metric",
        "geometry_status": "ok",
        "shot_start": 0,
        "start_reason": "window_start",
        "end_reason": "window_end",
        "time_gap_threshold_seconds": 0.15,
        "record_color": False,
        "intrinsics_source": "unavailable",
        "native_intrinsics": False,
        "files": {
            "depth": relative + "/depth.npy",
            "trajectory": relative + "/trajectory.npz",
            "timestamps": relative + "/timestamps.npy",
            "meta": relative + "/meta.json",
            "record": relative + "/record.json",
        },
    }


def sequence_index(rows=None, sources=None):
    rows = [sequence_row()] if rows is None else rows
    sources = [source_row()] if sources is None else sources
    files, seen = [], set()
    for row in rows:
        for path in row["files"].values():
            if path not in seen:
                seen.add(path)
                files.append({"path": path, "size": 1, "sha256": "1" * 64})
    return {
        "schema_version": SEQUENCE_INDEX_SCHEMA_VERSION_V2,
        "dataset_id": "dataset_" + "0" * 24,
        "export_rules_version": "sequence-export-v1",
        "sources": sources,
        "sequences": rows,
        "counts": {
            "inputs": sum(len(source["aliases"]) for source in sources),
            "videos": len(sources),
            "sequences": len(rows),
            "frames": sum(row["frames"] for row in rows),
        },
        "files": files,
    }


def bundle_manifest(index=None, files=None):
    index = index or sequence_index()
    rows = [
        ("index.html", "2" * 64),
        ("assets/dataset_index.js", "3" * 64),
        ("assets/dataset_index.css", "4" * 64),
        ("reports/summary.json", "5" * 64),
        ("reports/duplicates.json", "6" * 64),
        ("video_%s/source.json" % SHA_A, "7" * 64),
        ("video_%s/reports/summary.json" % SHA_A, "8" * 64),
        ("video_%s/reports/stages/vipe.json" % SHA_A, "9" * 64),
        ("video_%s/review/index.html" % SHA_A, "a" * 64),
        ("video_%s/review/assets/dataset_review.js" % SHA_A, "b" * 64),
    ]
    return {
        "schema_version": SEQUENCE_BUNDLE_SCHEMA_VERSION_V2,
        "dataset_id": index["dataset_id"],
        "profile": "zero-foundry",
        "training_eligible": False,
        "artifact_complete": True,
        "processing_complete": True,
        "sequence_available": True,
        "batch": {"batch_id": "batch_1"},
        "data": {"kind": "sequence", "manifest": "dataset.json",
                 "manifest_sha256": "d" * 64},
        "reports": {"summary": "reports/summary.json",
                    "duplicates": "reports/duplicates.json", "stages": []},
        "review": {"index": "index.html",
                   "assets": ["assets/dataset_index.js",
                              "assets/dataset_index.css"]},
        "counts": dict(index["counts"]),
        "files": files if files is not None else [
            {"path": path, "size": 1, "sha256": sha}
            for path, sha in rows],
    }


def test_source_sequence_path_is_root_relative():
    assert source_directory(SHA_A) == "video_" + SHA_A
    sequence_id = "sequence_" + SHORT
    assert source_sequence_path(SHA_A, sequence_id) == (
        "video_%s/sequence_%s" % (SHA_A, SHORT))
    with pytest.raises(ValueError):
        source_directory("a" * 63)
    with pytest.raises(ValueError):
        source_sequence_path(SHA_A, "clip_" + SHORT)
    with pytest.raises(ValueError):
        source_sequence_path("not-a-sha", sequence_id)


def test_sequence_id_survives_layout_change():
    identity = build_sequence_identity(SHA_A, [4, 7], "window_1", "domain_1")
    sequence_id = identity["sequence_id"]
    short = sequence_id[len("sequence_"):]
    legacy_path = "video_%s/clip_%s" % (SHA_A, short)
    assert identity["relative_path"] == "video_%s/sequence_%s" % (
        SHA_A, short)
    assert legacy_path != identity["relative_path"]
    assert source_sequence_path(SHA_A, sequence_id) == (
        identity["relative_path"])
    assert sequence_id == "sequence_" + short


def test_layout_version_changes_dataset_identity():
    batch = {"batch_id": "batch_1"}
    identity = build_sequence_dataset_identity(batch, {"export_color": False})
    assert identity["identity"]["source_layout_version"] == "source-layout-v2"
    legacy = dict(identity["identity"])
    legacy.pop("source_layout_version")
    assert identity["dataset_id"] != "dataset_" + digest(legacy)[:24]

    v1_manifest = read_json(FIXTURE / "manifest.json")
    assert resolve_sequence_layout(v1_manifest) == {
        "version": 1, "index_path": "sequences/dataset.json",
        "data_root": "sequences", "source_scoped": False}
    assert resolve_sequence_layout(bundle_manifest()) == {
        "version": 2, "index_path": "dataset.json",
        "data_root": ".", "source_scoped": True}


def test_frozen_v1_fixture_still_verifies():
    assert verify_sequence_dataset(FIXTURE)["passed"] is True


def test_v2_index_and_manifest_validate():
    index = sequence_index()
    validate_sequence_index(index)
    validate_sequence_bundle_manifest(bundle_manifest(index))


def test_cross_source_path_and_source_refs_are_rejected():
    cross = sequence_row(relative_path="video_%s/sequence_%s" % (SHA_B, SHORT))
    with pytest.raises(ValueError):
        validate_sequence_index(sequence_index([cross]))

    bad_source = source_row(source_path="video_%s/source.json" % SHA_B)
    with pytest.raises(ValueError):
        validate_sequence_index(sequence_index(sources=[bad_source]))

    bad_review = source_row(review_path="video_%s/review/index.html" % SHA_B)
    with pytest.raises(ValueError):
        validate_sequence_index(sequence_index(sources=[bad_review]))

    bad_counts = source_row(counts={"sequences": 2, "frames": 3})
    with pytest.raises(ValueError):
        validate_sequence_index(sequence_index(sources=[bad_counts]))


def test_unlisted_mutable_file_and_index_duplicate_are_rejected():
    for path in ("video_%s/review/decisions.jsonl" % SHA_A,
                 "video_%s/review/.review.lock" % SHA_A):
        manifest = bundle_manifest()
        manifest["files"].append(
            {"path": path, "size": 1, "sha256": "e" * 64})
        with pytest.raises(ValueError):
            validate_sequence_bundle_manifest(manifest)

    row = sequence_row()
    manifest = bundle_manifest()
    manifest["files"].append(
        {"path": row["files"]["depth"], "size": 1, "sha256": "e" * 64})
    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(manifest)

    manifest = bundle_manifest()
    manifest["files"].append(
        {"path": "dataset.json", "size": 1, "sha256": "e" * 64})
    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(manifest)
