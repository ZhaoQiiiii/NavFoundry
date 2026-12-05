"""候选包契约：manifest 身份、文件清单与包内读取路径。"""
from pathlib import Path

import pytest

from drone_pipeline.tasks.conversion.dataset_export.candidate_bundle_contract import (
    CANDIDATE_SCHEMA_VERSION,
    resolve_candidate_file,
    validate_candidate_manifest,
)


def manifest_payload():
    return {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "bundle_id": "candidate_" + "a" * 24,
        "bundle_kind": "candidate",
        "complete": True,
        "training_release_created": False,
        "training_eligible": False,
        "parent": {"dataset_version": "review_fixture", "manifest_sha256": "b" * 64},
        "derived": {"derivation_id": "wam_fixture", "base_derivation_id": None,
                    "manifest_sha256": "c" * 64, "annotation": None},
        "exporter": {"version": "candidate-bundle-exporter-v1", "code_sha256": "d" * 64,
                     "code_files": [{"path": "candidate_bundle_contract.py", "sha256": "e" * 64}]},
        "profiles": ["wam_camera_motion_native_v1", "vla_goal3d_native_v1"],
        "counts": {"samples": 1, "segments": 1, "wam_windows": 9, "vla_tasks": 1,
                   "motion_labels": 72, "navigation_goals": 9, "files": 12},
        "indexes": {"segments": "dataset/indexes/segments.jsonl",
                    "wam_windows": "dataset/indexes/wam_windows.jsonl",
                    "vla_tasks": "dataset/indexes/vla_tasks.jsonl"},
        "missing": [],
        "files": [
            {"path": "README.md", "size": 10, "sha256": "f" * 64},
            {"path": "dataset/indexes/segments.jsonl", "size": 10, "sha256": "0" * 64},
            {"path": "dataset/indexes/wam_windows.jsonl", "size": 10, "sha256": "1" * 64},
            {"path": "dataset/indexes/vla_tasks.jsonl", "size": 10, "sha256": "2" * 64},
        ],
    }


def test_manifest_declares_candidate_not_training_release():
    validate_candidate_manifest(manifest_payload())

    masquerades = [
        ("candidate_manifest_kind_not_candidate", {"bundle_kind": "training_release"}),
        ("candidate_manifest_schema_not_candidate", {"schema_version": "wam-training-release-v1"}),
        ("candidate_manifest_training_release_created", {"training_release_created": True}),
        ("candidate_manifest_training_eligible", {"training_eligible": True}),
    ]
    for code, override in masquerades:
        with pytest.raises(ValueError, match=code):
            validate_candidate_manifest({**manifest_payload(), **override})

    missing_parent = manifest_payload()
    del missing_parent["parent"]
    with pytest.raises(ValueError, match="candidate_manifest_invalid"):
        validate_candidate_manifest(missing_parent)

    missing_index = manifest_payload()
    missing_index["indexes"].pop("wam_windows")
    with pytest.raises(ValueError, match="candidate_manifest_invalid"):
        validate_candidate_manifest(missing_index)

    untracked_index = manifest_payload()
    untracked_index["files"] = [row for row in untracked_index["files"]
                                if not row["path"].endswith("vla_tasks.jsonl")]
    with pytest.raises(ValueError, match="candidate_index_not_in_inventory"):
        validate_candidate_manifest(untracked_index)

    self_listed = manifest_payload()
    self_listed["files"].append({"path": "dataset/manifest.json", "size": 1, "sha256": "9" * 64})
    with pytest.raises(ValueError, match="candidate_manifest_lists_itself"):
        validate_candidate_manifest(self_listed)

    duplicated = manifest_payload()
    duplicated["files"].append(dict(duplicated["files"][0]))
    with pytest.raises(ValueError, match="candidate_manifest_duplicate_file"):
        validate_candidate_manifest(duplicated)

    escaping = manifest_payload()
    escaping["files"].append({"path": "../escape.json", "size": 1, "sha256": "9" * 64})
    with pytest.raises(ValueError, match="candidate_path_parent_reference"):
        validate_candidate_manifest(escaping)


@pytest.mark.parametrize(("relative", "error"), [
    ("dataset/indexes/segments.jsonl", None),
    ("dataset/raw/asset_a.mp4", None),
    ("/etc/passwd", "candidate_path_absolute"),
    ("../outside.json", "candidate_path_parent_reference"),
    ("dataset/../../outside.json", "candidate_path_parent_reference"),
    ("s3://bucket/key.json", "candidate_path_remote_uri"),
    ("https://example.com/key.json", "candidate_path_remote_uri"),
    ("file:///etc/passwd", "candidate_path_remote_uri"),
    ("", "candidate_path_empty"),
])
def test_reader_paths_stay_inside_bundle(tmp_path, relative, error):
    root = tmp_path / "bundle"
    (root / "dataset/indexes").mkdir(parents=True)
    (root / "dataset/indexes/segments.jsonl").write_text("")
    (root / "dataset/raw").mkdir()
    (root / "dataset/raw/asset_a.mp4").write_bytes(b"")
    if error is None:
        assert resolve_candidate_file(root, relative) == root / relative
    else:
        with pytest.raises(ValueError, match=error):
            resolve_candidate_file(root, relative)


def test_reader_rejects_symlinks_that_leave_the_bundle(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (root / "outside_link.json").symlink_to(outside)
    with pytest.raises(ValueError, match="candidate_path_symlink"):
        resolve_candidate_file(root, "outside_link.json")
    inner = root / "inside.json"
    inner.write_text("{}")
    (root / "inside_link.json").symlink_to(inner)
    with pytest.raises(ValueError, match="candidate_path_symlink"):
        resolve_candidate_file(root, "inside_link.json")


def test_remote_source_uris_are_not_read_paths():
    """来源字段可以记录远端 URI；包内读取入口只接受相对路径。"""
    for uri in ("s3://bucket/key.mp4", "https://example.com/video.mp4"):
        with pytest.raises(ValueError, match="candidate_path_remote_uri"):
            resolve_candidate_file(Path("/nonexistent/bundle"), uri)
