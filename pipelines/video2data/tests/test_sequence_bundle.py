"""Atomic sequence package export and independent verification."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from sequence_data import load_sequence, read_depth_m
from video2data.common.storage.local import atomic_json, read_json, sha256
from video2data.tasks.conversion.dataset_export.managed_bundle import (
    export_managed_dataset,
)
from video2data.tasks.conversion.dataset_export.sequence_bundle import (
    export_sequence_dataset,
)
from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
    STAGE_ORDER,
)
from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
    verify_sequence_dataset,
)
from video2data.workflows.web_video_to_dataset.dataset_bundle import (
    managed_exit_code,
)

SHA_A = "a" * 64
POLICY = {"export_color": False}


def sequence_clip(sha=SHA_A, source_indices=(4, 5, 6), scale_status="predicted_metric"):
    indices = np.asarray(source_indices, dtype=np.int64)
    count = len(indices)
    times = indices.astype(np.float64) / 10.0
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.1 * times
    poses[:, 1, 3] = -0.2 * times
    poses[:, 2, 3] = 1.0 + 0.3 * times
    return {
        "video_id": sha,
        "sample_id": "video_1",
        "source_frame_range": [int(indices[0]), int(indices[-1]) + 1],
        "analysis_window_id": "window_1",
        "coordinate_domain": "domain_1",
        "timestamps": times,
        "camera_to_world": poses,
        "source_frame_indices": indices,
        "depth": np.full((count, 4, 5), 2.0, dtype=np.float32),
        "valid": np.ones((count, 4, 5), dtype=bool),
        "scale_status": scale_status,
        "geometry_status": "ok",
        "shot_start": 0,
        "start_reason": "window_start",
        "end_reason": "window_end",
        "time_gap_threshold_seconds": 0.15,
    }


def snapshot(clips, sources=None, processing_complete=True):
    sources = sources or [{"sample_id": "video_1", "path": "/input/a.mp4",
                           "sha256": SHA_A}]
    inputs = [{"sample_id": row["sample_id"],
               "source": {"sha256": row["sha256"],
                          "origin_name": row["sample_id"] + ".mp4"},
               "status": "succeeded", "reasons": [],
               "stages": {name: {"execution": "succeeded"}
                          for name in STAGE_ORDER}}
              for row in sources]
    return {
        "batch": {"batch_id": "batch_1", "inputs_sha256": "b" * 64,
                  "code_sha256": "c" * 64, "failure_state": "none"},
        "sources": sources,
        "clips": clips,
        "processing_complete": processing_complete,
        "reports": {"run_id": "run_1", "elapsed_seconds": 2.0,
                    "inputs": inputs,
                    "stages": {name: {"execution": "succeeded"}
                               for name in STAGE_ORDER},
                    "sampling": {}, "evidence": [],
                    "geometry_rejections": [], "segment_rejections": []},
    }


def review_resources(tmp_path):
    resources = {}
    for relative, content in (
            ("review/index.html", "<!doctype html><title>review</title>"),
            ("review/assets/dataset_review.js", "// js"),
            ("review/assets/dataset_review.css", "/* css */")):
        path = tmp_path / relative.replace("/", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        resources[relative] = path
    return resources


def export(tmp_path, payload, policy=None, output=None):
    output = output or (tmp_path / "output")
    result = export_sequence_dataset(
        payload, output, policy or POLICY, review_resources(tmp_path))
    return output, result


def first_sequence(bundle):
    index = read_json(bundle / "sequences/dataset.json")
    return bundle / "sequences" / index["sequences"][0]["relative_path"]


def test_sequence_bundle_publishes_only_after_validation(tmp_path, monkeypatch):
    broken = sequence_clip()
    del broken["depth"]
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="clip_depth_invalid"):
        export(tmp_path, snapshot([broken]), output=output)
    assert not [path for path in output.glob("dataset_*") if path.is_dir()]
    assert not list(output.glob(".staging-*"))

    import video2data.tasks.conversion.dataset_export.sequence_bundle as module

    monkeypatch.setattr(
        module, "verify_sequence_dataset",
        lambda bundle_dir: {"passed": False, "errors": ["injected failure"]})
    with pytest.raises(ValueError, match="sequence_bundle_verification_failed"):
        export(tmp_path, snapshot([sequence_clip()]), output=output)
    assert not [path for path in output.glob("dataset_*") if path.is_dir()]
    assert not list(output.glob(".staging-*"))


def test_sequence_bundle_is_move_safe_and_self_contained(tmp_path):
    output, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    assert verify_sequence_dataset(bundle)["passed"] is True

    moved = tmp_path / "relocated" / "dataset"
    moved.parent.mkdir()
    shutil.move(str(bundle), str(moved))
    shutil.rmtree(output)

    verification = verify_sequence_dataset(moved)
    assert verification["passed"] is True
    sequence = load_sequence(first_sequence(moved))
    assert read_depth_m(sequence, [0]).shape == (1, 4, 5)


def test_sequence_bundle_has_no_training_candidate_claim(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    manifest = read_json(Path(result["dataset_dir"]) / "manifest.json")
    assert result["training_eligible"] is False
    assert result["data_format"] == "sequence-v1"
    assert result["sequence_available"] is True
    assert manifest["training_eligible"] is False
    assert "training" not in manifest
    assert "training_candidate_available" not in manifest
    assert manifest["data"]["kind"] == "sequence"
    assert set(manifest["counts"]) == {"inputs", "videos",
                                       "sequences", "frames"}


def test_identical_export_reuses_verified_package(tmp_path):
    output, first = export(tmp_path, snapshot([sequence_clip()]))
    assert first["status"] == "created"
    _, second = export(tmp_path, snapshot([sequence_clip()]), output=output)
    assert second["status"] == "reused"
    assert second["dataset_dir"] == first["dataset_dir"]


def test_corrupt_existing_sequence_bundle_is_rejected(tmp_path):
    output, first = export(tmp_path, snapshot([sequence_clip()]))
    summary = Path(first["dataset_dir"]) / "reports/summary.json"
    summary.write_text("{}\n")

    with pytest.raises(ValueError, match="sequence_bundle_corrupt"):
        export(tmp_path, snapshot([sequence_clip()]), output=output)
    assert summary.read_text() == "{}\n"


def test_extra_file_or_tampered_record_is_rejected(tmp_path):
    _, first = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(first["dataset_dir"])
    (bundle / "sequences/stray.bin").write_bytes(b"stray")
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("unlisted_file" in error for error in verification["errors"])

    other_output = tmp_path / "other"
    _, second = export(tmp_path, snapshot([sequence_clip()]),
                       output=other_output)
    other = Path(second["dataset_dir"])
    record_path = first_sequence(other) / "record.json"
    record = read_json(record_path)
    record["status"] = "failed"
    atomic_json(record_path, record)
    verification = verify_sequence_dataset(other)
    assert verification["passed"] is False
    assert verification["errors"]


def test_zero_sequence_diagnostic_bundle_is_valid(tmp_path):
    _, result = export(
        tmp_path, snapshot([sequence_clip(scale_status="unverified")]))
    assert result["sequence_available"] is False
    assert result["counts"] == {"inputs": 1, "videos": 1,
                                "sequences": 0, "frames": 0}
    bundle = Path(result["dataset_dir"])
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is True
    assert verification["sequence_available"] is False
    summary = read_json(bundle / "reports/summary.json")
    assert summary["sequence_counts"]["sequences"] == 0
    sampling = read_json(bundle / "reports/stages/sampling.json")
    assert sampling["execution"] == "not_executed"
    assert sampling["reason"] == "deferred_to_zerowam"


def test_sequence_manifest_cannot_claim_wrong_counts(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    manifest = read_json(bundle / "manifest.json")
    manifest["counts"]["frames"] += 1
    atomic_json(bundle / "manifest.json", manifest)
    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("root_counts_mismatch" in error
               for error in verification["errors"])

    corrupt_index = tmp_path / "corrupt_index"
    _, second = export(tmp_path, snapshot([sequence_clip()]),
                       output=corrupt_index)
    second_bundle = Path(second["dataset_dir"])
    index_path = second_bundle / "sequences/dataset.json"
    index = read_json(index_path)
    index["counts"]["frames"] += 1
    atomic_json(index_path, index)
    verification = verify_sequence_dataset(second_bundle)
    assert verification["passed"] is False
    assert any("index_digest_mismatch" in error
               for error in verification["errors"])


def test_managed_verifier_routes_sequence_bundle_and_rejects_unknown(tmp_path):
    from video2data.tasks.evaluation.manifest_validate.managed_bundle import (
        verify_managed_dataset,
    )

    _, result = export(tmp_path, snapshot([sequence_clip()]))
    routed = verify_managed_dataset(Path(result["dataset_dir"]))
    assert routed["passed"] is True
    assert routed["sequence_available"] is True
    assert routed["training_candidate_available"] is False

    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "manifest.json").write_text(
        json.dumps({"schema_version": "other/schema"}), encoding="utf-8")
    rejected = verify_managed_dataset(unknown)
    assert rejected["passed"] is False
    assert any("unknown_manifest_schema" in error
               for error in rejected["errors"])


def test_default_data_format_preserves_phase1_behavior(tmp_path):
    from video2data.tests.test_managed_bundle import (
        POLICY as phase1_policy,
        make_clip,
        review_resources as phase1_resources,
        snapshot as phase1_snapshot,
    )
    from video2data.tasks.conversion.dataset_export.managed_bundle_contract import (
        build_dataset_identity,
    )

    payload = phase1_snapshot([make_clip()])
    output = tmp_path / "phase1"
    default = export_managed_dataset(
        payload, output, phase1_policy, phase1_resources(tmp_path))
    assert default["data_format"] == "phase1-v1"
    assert default["dataset_id"] == build_dataset_identity(
        payload["batch"], phase1_policy)["dataset_id"]
    manifest = read_json(Path(default["dataset_dir"]) / "manifest.json")
    assert "data_format" not in manifest

    explicit = export_managed_dataset(
        payload, output, dict(phase1_policy, data_format="phase1-v1"),
        phase1_resources(tmp_path))
    assert explicit["status"] == "reused"
    assert explicit["dataset_dir"] == default["dataset_dir"]


def test_unknown_data_format_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown_data_format"):
        export_managed_dataset(
            snapshot([sequence_clip()]), tmp_path / "output",
            dict(POLICY, data_format="sequence-v2"),
            review_resources(tmp_path))
    assert not list((tmp_path / "output").glob("dataset_*"))


def test_sequence_pure_export_never_calls_models_or_build_phase1_samples(
        tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("model or window path called")

    monkeypatch.setattr(
        "video2data.tasks.segmentation.phase1_windows.build_phase1_samples",
        forbidden)
    monkeypatch.setattr(
        "video2data.workflows.web_video_to_dataset.workflow.Workflow.execute",
        forbidden)

    _, result = export(
        tmp_path, snapshot([sequence_clip()]),
        policy=dict(POLICY, data_format="sequence-v1"))
    assert result["status"] == "created"
    assert verify_sequence_dataset(
        Path(result["dataset_dir"]))["passed"] is True


def test_sequence_bundle_requires_deferred_reports(tmp_path):
    _, result = export(tmp_path, snapshot([sequence_clip()]))
    bundle = Path(result["dataset_dir"])
    manifest = read_json(bundle / "manifest.json")
    removed = ["reports/stages/geometry.json", "reports/stages/sampling.json"]
    manifest["reports"]["stages"] = [
        path for path in manifest["reports"]["stages"] if path not in removed]
    manifest["files"] = [
        row for row in manifest["files"] if row["path"] not in removed]
    atomic_json(bundle / "manifest.json", manifest)
    for relative in removed:
        (bundle / relative).unlink()

    verification = verify_sequence_dataset(bundle)
    assert verification["passed"] is False
    assert any("geometry" in error for error in verification["errors"])
    assert any("sampling" in error for error in verification["errors"])


def test_sequence_exit_codes(tmp_path):
    _, complete = export(
        tmp_path / "complete", snapshot([sequence_clip()]),
        policy=dict(POLICY, data_format="sequence-v1"))
    assert complete["data_format"] == "sequence-v1"
    assert managed_exit_code(complete) == 0

    _, partial = export(
        tmp_path / "partial",
        snapshot([sequence_clip()], processing_complete=False),
        policy=dict(POLICY, data_format="sequence-v1"))
    assert managed_exit_code(partial) == 1
    assert verify_sequence_dataset(
        Path(partial["dataset_dir"]))["passed"] is True

    _, empty = export(
        tmp_path / "empty",
        snapshot([sequence_clip(scale_status="unverified")]),
        policy=dict(POLICY, data_format="sequence-v1"))
    assert managed_exit_code(empty) == 1

    assert managed_exit_code({"ok": False}) == 2
