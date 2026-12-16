"""Sequence index/bundle contracts and content-derived identities."""

import pytest

from video2data.shared.contracts.sequence_bundle import (
    SEQUENCE_BUNDLE_SCHEMA_VERSION,
    SEQUENCE_DATA_FORMAT,
    SEQUENCE_INDEX_SCHEMA_VERSION,
    SEQUENCE_RECORD_SCHEMA_VERSION,
    build_sequence_dataset_identity,
    build_sequence_identity,
    build_source_rows,
    sequence_relative_parts,
    validate_sequence_bundle_manifest,
    validate_sequence_index,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHORT = "c" * 24


def source_row(video_id=SHA_A):
    return {
        "video_id": video_id,
        "sha256": video_id,
        "aliases": ["a.mp4"],
        "input_ids": ["sample_1"],
        "split": "train",
        "source_path": "video_%s/source.json" % video_id,
        "reports": {
            "summary": "video_%s/reports/summary.json" % video_id,
            "stages": ["video_%s/reports/stages/vipe.json" % video_id],
        },
        "status": "succeeded",
        "counts": {"sequences": 1, "frames": 3},
    }


def sequence_row(sequence_id=None, video_id=SHA_A, relative_path=None,
                 frames=3, record_color=False, intrinsics_source="unavailable",
                 native_intrinsics=False):
    sequence_id = sequence_id or "sequence_" + SHORT
    relative_path = relative_path or "video_%s/sequence_%s" % (
        video_id, SHORT)
    files = {
        "depth": relative_path + "/depth.npy",
        "trajectory": relative_path + "/trajectory.npz",
        "timestamps": relative_path + "/timestamps.npy",
        "meta": relative_path + "/meta.json",
        "record": relative_path + "/record.json",
    }
    if record_color:
        files["rgb"] = relative_path + "/rgb.npy"
    return {
        "sequence_id": sequence_id,
        "video_id": video_id,
        "relative_path": relative_path,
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
        "record_color": record_color,
        "intrinsics_source": intrinsics_source,
        "native_intrinsics": native_intrinsics,
        "files": files,
    }


def sequence_index(rows=None, sources=None, counts=None):
    rows = [sequence_row()] if rows is None else rows
    sources = [source_row()] if sources is None else sources
    seen = set()
    files = []
    for row in rows:
        for path in row["files"].values():
            if path in seen:
                continue
            seen.add(path)
            files.append({"path": path, "size": 1, "sha256": "1" * 64})
    counts = counts or {
        "inputs": sum(len(source["aliases"]) for source in sources),
        "videos": len(sources),
        "sequences": len(rows),
        "frames": sum(row["frames"] for row in rows),
    }
    return {
        "schema_version": SEQUENCE_INDEX_SCHEMA_VERSION,
        "dataset_id": "dataset_" + "0" * 24,
        "export_rules_version": "sequence-export",
        "sources": sources,
        "sequences": rows,
        "counts": counts,
        "files": files,
    }


def bundle_manifest(index=None, **overrides):
    index = index or sequence_index()
    manifest = {
        "schema_version": SEQUENCE_BUNDLE_SCHEMA_VERSION,
        "dataset_id": index["dataset_id"],
        "profile": "zero-foundry",
        "training_eligible": False,
        "artifact_complete": True,
        "processing_complete": True,
        "sequence_available": index["counts"]["sequences"] > 0,
        "batch": {"batch_id": "batch_1"},
        "data": {"kind": "sequence", "manifest": "dataset.json",
                 "manifest_sha256": "2" * 64},
        "reports": {"summary": "reports/summary.json",
                    "duplicates": "reports/duplicates.json"},
        "review": {"index": "index.html"},
        "counts": dict(index["counts"]),
        "files": [
            {"path": "reports/summary.json", "size": 1, "sha256": "3" * 64},
            {"path": "reports/duplicates.json", "size": 1,
             "sha256": "4" * 64},
            {"path": "index.html", "size": 1, "sha256": "5" * 64},
        ],
    }
    manifest.update(overrides)
    return manifest


def test_fixed_schema_values_and_two_level_inventory():
    assert SEQUENCE_RECORD_SCHEMA_VERSION == "zero-foundry/sequence"
    assert SEQUENCE_INDEX_SCHEMA_VERSION == "zero-foundry/sequence-index"
    assert SEQUENCE_BUNDLE_SCHEMA_VERSION == "zero-foundry/sequence-dataset"

    index = sequence_index()
    validate_sequence_index(index)
    manifest = bundle_manifest(index)
    validate_sequence_bundle_manifest(manifest)
    assert manifest["data"]["kind"] == "sequence"
    assert manifest["data"]["manifest"] == "dataset.json"
    assert set(manifest["counts"]) == {"inputs", "videos",
                                       "sequences", "frames"}
    assert "training" not in manifest

    with pytest.raises(ValueError):
        validate_sequence_index(
            dict(index, schema_version="other/sequence-index"))

    legacy_source = source_row()
    legacy_source["review_path"] = "video_%s/review/index.html" % SHA_A
    with pytest.raises(ValueError):
        validate_sequence_index(sequence_index(sources=[legacy_source]))


def test_index_rejects_absolute_escaping_paths_and_duplicate_ids():
    for bad_path in ("/absolute/depth.npy", "../escape/depth.npy",
                     "video_a/clip_b/../../depth.npy"):
        row = sequence_row()
        row["files"]["depth"] = bad_path
        with pytest.raises(ValueError):
            validate_sequence_index(sequence_index([row]))

    duplicated = sequence_index([sequence_row(), sequence_row()])
    with pytest.raises(ValueError, match="duplicate"):
        validate_sequence_index(duplicated)

    sources = [source_row(SHA_A), source_row(SHA_A)]
    with pytest.raises(ValueError, match="duplicate"):
        validate_sequence_index(sequence_index([sequence_row()], sources))

    index = sequence_index()
    index["files"].append({"path": "dataset.json", "size": 1,
                           "sha256": "1" * 64})
    with pytest.raises(ValueError):
        validate_sequence_index(index)


def test_index_rejects_counts_that_do_not_reconcile():
    index = sequence_index()
    index["counts"]["frames"] = 99
    with pytest.raises(ValueError, match="counts"):
        validate_sequence_index(index)

    missing_file = sequence_index()
    missing_file["files"] = missing_file["files"][:-1]
    with pytest.raises(ValueError, match="inventory"):
        validate_sequence_index(missing_file)


def test_bundle_manifest_owns_only_reports_and_review():
    manifest = bundle_manifest()
    validate_sequence_bundle_manifest(manifest)

    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(dict(
            manifest, data=dict(manifest["data"], kind="training")))

    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(dict(
            manifest, data=dict(manifest["data"], manifest_sha256="bad")))

    duplicated = bundle_manifest()
    duplicated["files"].append(
        {"path": "dataset.json", "size": 1, "sha256": "6" * 64})
    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(duplicated)

    listed_manifest = bundle_manifest()
    listed_manifest["files"].append(
        {"path": "manifest.json", "size": 1, "sha256": "6" * 64})
    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(listed_manifest)

    bad_review = bundle_manifest()
    bad_review["review"] = {"index": "video_x/review/index.html"}
    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(bad_review)

    legacy_review = bundle_manifest()
    legacy_review["review"] = {"index": "index.html", "assets": []}
    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(legacy_review)

    missing_reference = bundle_manifest()
    missing_reference["files"] = [
        row for row in missing_reference["files"]
        if row["path"] != "reports/summary.json"]
    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(missing_reference)

    inconsistent = bundle_manifest()
    inconsistent["sequence_available"] = True
    inconsistent["counts"]["sequences"] = 0
    with pytest.raises(ValueError):
        validate_sequence_bundle_manifest(inconsistent)


def test_sequence_identity_ignores_training_window_policy():
    batch = {"batch_id": "batch_1"}
    policy_a = {"history_seconds": 0.5,
                "frame_offsets_seconds": [0.0, 0.2, 0.4],
                "pts_tolerance_seconds": 0.04, "export_color": False,
                "split_seed": 0}
    policy_b = dict(policy_a, history_seconds=1.5,
                    frame_offsets_seconds=[0.0, 0.5, 1.0],
                    pts_tolerance_seconds=0.2)

    identity_a = build_sequence_dataset_identity(batch, policy_a)
    identity_b = build_sequence_dataset_identity(batch, policy_b)
    assert identity_a["dataset_id"] == identity_b["dataset_id"]
    assert identity_a["identity"]["data_format"] == "sequence"
    assert identity_a["identity"]["export_rules_version"] == "sequence-export"

    sequence = build_sequence_identity(SHA_A, [4, 6], "window_1", "domain_1")
    same = build_sequence_identity(SHA_A, [4, 6], "window_1", "domain_1")
    assert sequence == same

    other_video = build_sequence_identity(
        SHA_B, [4, 6], "window_1", "domain_1")
    assert other_video["sequence_id"] != sequence["sequence_id"]

    formatted = build_sequence_dataset_identity(
        batch, dict(policy_a, data_format="legacy-format"))
    assert formatted["dataset_id"] == identity_a["dataset_id"]

    color = build_sequence_dataset_identity(
        batch, dict(policy_a, export_color=True))
    assert color["dataset_id"] != identity_a["dataset_id"]

    other_range = build_sequence_identity(SHA_A, [5, 7], "window_1", "domain_1")
    other_domain = build_sequence_identity(
        SHA_A, [4, 6], "window_1", "domain_2")
    assert other_range["sequence_id"] != sequence["sequence_id"]
    assert other_domain["sequence_id"] != sequence["sequence_id"]


def test_dataset_identity_ignores_output_profile():
    batch = {"batch_id": "batch_1"}
    policy = {"export_color": False, "split_seed": 0}
    base = build_sequence_dataset_identity(batch, policy)
    profiled = build_sequence_dataset_identity(
        batch, dict(policy, output_profile="candidate-bundle"))
    assert profiled["dataset_id"] == base["dataset_id"]

    color = build_sequence_dataset_identity(
        batch, dict(policy, export_color=True))
    seed = build_sequence_dataset_identity(
        batch, dict(policy, split_seed=1))
    assert color["dataset_id"] != base["dataset_id"]
    assert seed["dataset_id"] != base["dataset_id"]


def test_split_gap_policy_changes_sequence_dataset_identity():
    batch = {"batch_id": "batch_1"}
    policy = {"export_color": False, "max_gap_factor": 1.5,
              "history_seconds": 0.5}
    wider_gap = dict(policy, max_gap_factor=3.0)
    assert (build_sequence_dataset_identity(batch, policy)["dataset_id"]
            != build_sequence_dataset_identity(
                batch, wider_gap)["dataset_id"])


def test_export_rules_change_sequence_dataset_identity(monkeypatch):
    import video2data.shared.contracts.sequence_bundle as contract

    before = build_sequence_dataset_identity({"batch_id": "batch_1"}, {})
    monkeypatch.setattr(contract, "SEQUENCE_EXPORT_RULES_VERSION",
                        "next-sequence-export")
    after = build_sequence_dataset_identity({"batch_id": "batch_1"}, {})
    assert before["dataset_id"] != after["dataset_id"]


def test_source_rows_group_duplicate_bytes_and_keep_aliases():
    rows = build_source_rows([
        {"sample_id": "video_1", "path": "/input/first.mp4", "sha256": SHA_A},
        {"sample_id": "video_2", "path": "/duplicate/second.mp4", "sha256": SHA_A},
        {"sample_id": "video_3", "path": "/input/other.mp4", "sha256": SHA_B},
    ])
    assert len(rows) == 2
    by_video = {row["video_id"]: row for row in rows}
    assert by_video[SHA_A]["aliases"] == ["/input/first.mp4",
                                          "/duplicate/second.mp4"]
    assert by_video[SHA_A]["input_ids"] == ["video_1", "video_2"]
    assert by_video[SHA_B]["aliases"] == ["/input/other.mp4"]

    aliased = build_source_rows([{"sample_id": "video_4",
                                  "path": "/input/first.mp4",
                                  "sha256": SHA_A,
                                  "aliases": ["/duplicate/second.mp4"]}])
    assert aliased[0]["aliases"] == ["/input/first.mp4",
                                     "/duplicate/second.mp4"]


def test_relative_parts_reject_remote_absolute_and_parent_paths():
    for bad_path in ("/etc/passwd", "../outside.json", "a/../../outside.json",
                     "s3://bucket/key.json", "file:///etc/passwd", "", "."):
        with pytest.raises(ValueError):
            sequence_relative_parts(bad_path, "sequence_index")
    assert sequence_relative_parts(
        "video_x/sequence_y/depth.npy", "sequence_index") == (
            "video_x", "sequence_y", "depth.npy")


def test_sequence_schema_names_have_no_version_suffix():
    from video2data.shared.sequence_data.contract import SEQUENCE_SCHEMA

    assert SEQUENCE_SCHEMA == "zero-foundry/sequence"
    assert SEQUENCE_RECORD_SCHEMA_VERSION == "zero-foundry/sequence"
    assert SEQUENCE_INDEX_SCHEMA_VERSION == "zero-foundry/sequence-index"
    assert SEQUENCE_BUNDLE_SCHEMA_VERSION == "zero-foundry/sequence-dataset"
    assert SEQUENCE_DATA_FORMAT == "sequence"


def test_other_schema_names_have_distinct_dataset_identity():
    from video2data.shared.storage.local import digest

    identity = build_sequence_dataset_identity({"batch_id": "batch_1"}, {})
    legacy = dict(identity["identity"])
    legacy["schema_version"] = "zero-foundry/sequence-dataset-legacy-two"
    legacy["data_format"] = "legacy-sequence"
    legacy_id = "dataset_" + digest(legacy)[:24]
    assert identity["dataset_id"] != legacy_id


def test_schema_directory_resolves_after_move():
    from video2data.shared.contracts.sequence_bundle import SCHEMA_DIRECTORY
    assert SCHEMA_DIRECTORY.name == "schemas"
    assert SCHEMA_DIRECTORY.is_dir()
