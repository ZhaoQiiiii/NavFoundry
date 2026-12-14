"""Managed dataset contract: stable identities, inventory ownership and safe paths."""
from pathlib import Path

import pytest

from video2data.tasks.conversion.dataset_export.managed_bundle_contract import (
    MANAGED_SCHEMA_VERSION,
    TRAINING_SCHEMA_VERSION,
    build_clip_identity,
    build_dataset_identity,
    build_source_rows,
    resolve_managed_file,
    validate_managed_manifest,
    validate_training_manifest,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def interval(start=0, end=10, window="window_1", domain="domain_1"):
    return {"start_frame": start, "end_frame_exclusive": end,
            "analysis_window_id": window, "coordinate_domain": domain}


def root_manifest(**overrides):
    payload = {
        "schema_version": MANAGED_SCHEMA_VERSION,
        "dataset_id": "dataset_" + "0" * 24,
        "profile": MANAGED_SCHEMA_VERSION,
        "training_eligible": False,
        "artifact_complete": True,
        "processing_complete": True,
        "training_candidate_available": True,
        "batch": {"batch_id": "batch_1", "inputs_sha256": "c" * 64,
                  "code_sha256": "d" * 64, "failure_state": "none"},
        "training": {"manifest": "training/dataset.json", "manifest_sha256": "e" * 64,
                     "clips": 1, "samples": 1},
        "reports": {"summary": "reports/summary.json",
                    "stages": ["reports/stages/register.json"]},
        "review": {"index": "review/index.html",
                   "assets": ["review/assets/dataset_review.js"],
                   "decisions": "review/decisions.jsonl"},
        "counts": {"inputs": 1, "clips": 1, "samples": 1},
        "files": [
            {"path": "reports/summary.json", "size": 1, "sha256": "1" * 64},
            {"path": "reports/stages/register.json", "size": 1, "sha256": "2" * 64},
            {"path": "review/index.html", "size": 1, "sha256": "3" * 64},
            {"path": "review/assets/dataset_review.js", "size": 1, "sha256": "4" * 64},
        ],
    }
    payload.update(overrides)
    return payload


def training_manifest(**overrides):
    clip_id = "clip_" + "a" * 24
    relative = f"clips/video_{SHA_A}/{clip_id}"
    payload = {
        "schema_version": TRAINING_SCHEMA_VERSION,
        "dataset_id": "dataset_" + "0" * 24,
        "training_eligible": False,
        "state_kind": "camera_proxy",
        "goal_kind": "hindsight_terminal",
        "policy": {"export_color": False},
        "sources": [{"video_id": SHA_A, "sha256": SHA_A,
                     "aliases": ["/input/a.mp4"], "split": "train"}],
        "clips": [{
            "clip_id": clip_id,
            "video_id": SHA_A,
            "relative_path": relative,
            "source_frame_range": [0, 10],
            "analysis_window_id": "window_1",
            "coordinate_domain": "domain_1",
            "split": "train",
            "frames": 10,
            "windows": 1,
            "files": {"depth": relative + "/depth.npy",
                      "samples": relative + "/samples.npz",
                      "trajectory": relative + "/trajectory.npz"},
        }],
        "counts": {"inputs": 1, "videos": 1, "clips": 1, "samples": 1},
        "files": [
            {"path": relative + "/depth.npy", "size": 1, "sha256": "5" * 64},
            {"path": relative + "/samples.npz", "size": 1, "sha256": "6" * 64},
            {"path": relative + "/trajectory.npz", "size": 1, "sha256": "7" * 64},
        ],
    }
    payload.update(overrides)
    return payload


def test_format_selector_does_not_change_clip_identity():
    policy = {"export_color": False}
    formatted = dict(policy, data_format="phase1-v1")
    first = build_clip_identity({"sha256": SHA_A, "path": "/input/a.mp4"},
                                interval(), policy)
    second = build_clip_identity({"sha256": SHA_A, "path": "/input/a.mp4"},
                                 interval(), formatted)
    assert first["clip_id"] == second["clip_id"]
    assert first["relative_path"] == second["relative_path"]


def test_two_videos_and_multiple_shots_have_distinct_ids():
    policy = {"export_color": False}
    source_a = {"sha256": SHA_A, "path": "/input/a.mp4"}
    source_b = {"sha256": SHA_B, "path": "/input/b.mp4"}
    identities = [
        build_clip_identity(source_a, interval(0, 10, "window_1", "domain_1"), policy),
        build_clip_identity(source_a, interval(10, 20, "window_2", "domain_2"), policy),
        build_clip_identity(source_b, interval(0, 10, "window_1", "domain_1"), policy),
        build_clip_identity(source_b, interval(10, 20, "window_2", "domain_2"), policy),
    ]
    assert len({row["clip_id"] for row in identities}) == 4
    for row in identities:
        assert row["relative_path"] == f"training/clips/video_{row['video_id']}/{row['clip_id']}"
        assert row["video_id"] in {SHA_A, SHA_B}
    longer = build_clip_identity(source_a, interval(0, 11, "window_1", "domain_1"), policy)
    assert longer["clip_id"] != identities[0]["clip_id"]


def test_duplicate_bytes_keep_aliases_but_share_video_id():
    rows = build_source_rows([
        {"sample_id": "video_1", "path": "/input/first.mp4", "sha256": SHA_A},
        {"sample_id": "video_2", "path": "/duplicate/second.mp4", "sha256": SHA_A},
        {"sample_id": "video_3", "path": "/input/other.mp4", "sha256": SHA_B},
    ])
    assert len(rows) == 2
    by_video = {row["video_id"]: row for row in rows}
    assert by_video[SHA_A]["aliases"] == ["/input/first.mp4", "/duplicate/second.mp4"]
    assert by_video[SHA_B]["aliases"] == ["/input/other.mp4"]

    aliased = build_source_rows([{"sample_id": "video_4", "path": "/input/first.mp4",
                                  "sha256": SHA_A,
                                  "aliases": ["/duplicate/second.mp4"]}])
    assert aliased[0]["aliases"] == ["/input/first.mp4", "/duplicate/second.mp4"]

    policy = {"export_color": False}
    first = build_clip_identity({"sha256": SHA_A, "path": "/input/first.mp4"},
                                interval(), policy)
    second = build_clip_identity({"sha256": SHA_A, "path": "/duplicate/second.mp4"},
                                 interval(), policy)
    assert first["video_id"] == second["video_id"] == SHA_A
    assert first["clip_id"] == second["clip_id"]


def test_color_changes_dataset_identity():
    batch = {"batch_id": "batch_1", "inputs_sha256": "c" * 64,
             "code_sha256": "d" * 64, "models": {"vipe": "v1"},
             "failure_state": "none"}
    without_color = build_dataset_identity(batch, {"export_color": False})
    with_color = build_dataset_identity(batch, {"export_color": True})
    assert without_color["dataset_id"] != with_color["dataset_id"]
    reordered = dict(reversed(list(batch.items())))
    assert (build_dataset_identity(reordered, {"export_color": False})["dataset_id"]
            == without_color["dataset_id"])
    failed = build_dataset_identity({**batch, "failure_state": "partial"},
                                    {"export_color": False})
    assert failed["dataset_id"] != without_color["dataset_id"]


def test_export_rules_version_changes_dataset_identity():
    batch = {"batch_id": "batch_1", "inputs_sha256": "c" * 64,
             "code_sha256": "d" * 64, "models": {"vipe": "v1"},
             "failure_state": "none", "export_rules_version": "video-cleaning-export-v1"}
    first = build_dataset_identity(batch, {"export_color": False})
    same = build_dataset_identity(dict(batch), {"export_color": False})
    upgraded = build_dataset_identity(
        {**batch, "export_rules_version": "video-cleaning-export-v2"},
        {"export_color": False})
    assert first["dataset_id"] == same["dataset_id"]
    assert upgraded["dataset_id"] != first["dataset_id"]


def test_training_inventory_is_owned_only_by_training_manifest():
    validate_training_manifest(training_manifest())

    root = root_manifest()
    validate_managed_manifest(root)
    leaked = root_manifest(files=root["files"] + [
        {"path": "training/clips/video_" + SHA_A + "/clip_" + "a" * 24 + "/depth.npy",
         "size": 1, "sha256": "8" * 64}])
    with pytest.raises(ValueError, match="managed_manifest_duplicates_training_inventory"):
        validate_managed_manifest(leaked)

    duplicated = training_manifest()
    duplicated["files"].append(dict(duplicated["files"][0]))
    with pytest.raises(ValueError, match="training_manifest_duplicate_file"):
        validate_training_manifest(duplicated)

    orphan = training_manifest()
    orphan["files"].append({"path": "clips/extra.bin", "size": 1, "sha256": "9" * 64})
    with pytest.raises(ValueError, match="training_manifest_orphan_file"):
        validate_training_manifest(orphan)

    self_listed = training_manifest()
    self_listed["files"].append({"path": "dataset.json", "size": 1, "sha256": "9" * 64})
    with pytest.raises(ValueError, match="training_manifest_lists_itself"):
        validate_training_manifest(self_listed)


def test_decisions_are_excluded_from_frozen_inventory():
    for path, code in (("review/decisions.jsonl", "managed_manifest_lists_mutable_review"),
                       ("review/.review.lock", "managed_manifest_lists_mutable_review"),
                       ("manifest.json", "managed_manifest_lists_itself")):
        payload = root_manifest()
        payload["files"].append({"path": path, "size": 1, "sha256": "9" * 64})
        with pytest.raises(ValueError, match=code):
            validate_managed_manifest(payload)

    decisions_like = root_manifest()
    decisions_like["review"]["decisions"] = "review/other.jsonl"
    with pytest.raises(ValueError, match="managed_manifest_invalid"):
        validate_managed_manifest(decisions_like)


def test_unsafe_paths_are_rejected(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    for relative in ("/etc/passwd", "../outside.json", "training/../../outside.json",
                     "s3://bucket/key.json", "", "."):
        with pytest.raises(ValueError):
            resolve_managed_file(root, relative)

    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (root / "escape.json").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink_not_allowed"):
        resolve_managed_file(root, "escape.json")

    absolute = training_manifest()
    absolute["files"].append({"path": "/etc/passwd", "size": 1, "sha256": "9" * 64})
    with pytest.raises(ValueError, match="training_manifest_path"):
        validate_training_manifest(absolute)

    escaping = root_manifest()
    escaping["files"].append({"path": "../escape.json", "size": 1, "sha256": "9" * 64})
    with pytest.raises(ValueError, match="managed_manifest_path"):
        validate_managed_manifest(escaping)
