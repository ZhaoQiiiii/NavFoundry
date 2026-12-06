"""Atomic managed package export and independent verification."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from common.storage.local import atomic_json, read_json, sha256
from drone_pipeline.managed_publication import append_managed_review
from drone_pipeline.tasks.conversion.dataset_export.managed_bundle import (
    export_managed_dataset,
)
from drone_pipeline.tasks.conversion.dataset_export.managed_bundle_contract import (
    build_clip_identity,
)
from drone_pipeline.tasks.evaluation.dataset_statistics.managed_reports import (
    STAGE_ORDER,
)
from drone_pipeline.tasks.evaluation.manifest_validate.managed_bundle import (
    verify_managed_dataset,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
POLICY = {"export_color": False, "history_seconds": 0.5,
          "pts_tolerance_seconds": 0.04, "max_gap_factor": 1.5}


def make_clip(sha=SHA_A, count=30, window="window_1", domain="domain_1",
              scale_status="predicted_metric"):
    source_indices = np.arange(count, dtype=np.int64)
    times = source_indices.astype(float) / 10.0
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.5 * times
    poses[:, 1, 3] = -0.2 * times
    poses[:, 2, 3] = 1.0 + 0.3 * times
    identity = build_clip_identity(
        {"sha256": sha},
        {"start_frame": 0, "end_frame_exclusive": count,
         "analysis_window_id": window, "coordinate_domain": domain}, POLICY)
    return dict(identity, sample_id="video_1", analysis_window_id=window,
                coordinate_domain=domain, source_frame_range=[0, count],
                shot_start=0, scale_status=scale_status, timestamps=times,
                camera_to_world=poses, source_frame_indices=source_indices,
                frame_valid=np.ones(count, dtype=bool),
                depth=np.full((count, 4, 5), 2.0, dtype=np.float32),
                valid=np.ones((count, 4, 5), dtype=bool))


def snapshot(clips, sources=None, inputs=None, processing_complete=True):
    sources = sources or [{"sample_id": "video_1", "path": "/input/a.mp4",
                           "sha256": SHA_A}]
    inputs = inputs or [{"sample_id": row["sample_id"],
                         "source": {"sha256": row["sha256"],
                                    "origin_name": row["sample_id"] + ".mp4"},
                         "status": "succeeded", "reasons": [],
                         "stages": {name: {"execution": "succeeded"}
                                    for name in STAGE_ORDER}}
                        for row in sources]
    sampling = {clip["clip_id"]: {"counts": {"candidates": len(clip["timestamps"]),
                                             "kept": 0, "rejected": 0},
                                  "rejections": []}
                for clip in clips}
    return {"batch": {"batch_id": "batch_1", "inputs_sha256": "c" * 64,
                      "code_sha256": "d" * 64, "failure_state": "none"},
            "sources": sources, "clips": clips,
            "processing_complete": processing_complete,
            "training_candidate_available": True,
            "reports": {"run_id": "run_1", "elapsed_seconds": 2.0,
                        "inputs": inputs,
                        "stages": {name: {"execution": "succeeded"}
                                   for name in STAGE_ORDER},
                        "sampling": sampling, "evidence": []}}


def review_resources(tmp_path):
    resources = {}
    for relative, content in (("review/index.html", "<!doctype html><title>review</title>"),
                              ("review/assets/dataset_review.js", "// js"),
                              ("review/assets/dataset_review.css", "/* css */")):
        path = tmp_path / relative.replace("/", "_")
        path.write_text(content)
        resources[relative] = path
    return resources


def export(tmp_path, payload, policy=None):
    output = tmp_path / "output"
    result = export_managed_dataset(payload, output, policy or POLICY,
                                    review_resources(tmp_path))
    return output, result


def test_staging_failure_never_publishes_complete_directory(tmp_path):
    broken = make_clip()
    del broken["depth"]
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="clip_depth_invalid"):
        export_managed_dataset(snapshot([broken]), output, POLICY,
                               review_resources(tmp_path))
    assert not [path for path in output.glob("dataset_*") if path.is_dir()]


def test_identical_export_reuses_verified_package(tmp_path):
    output, first = export(tmp_path, snapshot([make_clip()]))
    assert first["status"] == "created"
    assert first["training_eligible"] is False
    assert verify_managed_dataset(Path(first["dataset_dir"]))["passed"] is True
    manifest = read_json(Path(first["dataset_dir"]) / "manifest.json")
    assert manifest["artifact_complete"] is True
    assert manifest["processing_complete"] is True
    assert manifest["training_candidate_available"] is True
    _, second = export(tmp_path, snapshot([make_clip()]))
    assert second["status"] == "reused"
    assert second["dataset_dir"] == first["dataset_dir"]


def test_export_rules_upgrade_does_not_reuse_previous_bundle(tmp_path):
    v1 = snapshot([make_clip()])
    v1["batch"]["export_rules_version"] = "video-cleaning-export-v1"
    output, first = export(tmp_path, v1)
    assert first["status"] == "created"
    old_manifest = read_json(Path(first["dataset_dir"]) / "manifest.json")
    assert old_manifest["batch"]["export_rules_version"] == "video-cleaning-export-v1"
    old_inventory = old_manifest["files"]
    _, repeated = export(tmp_path, v1)
    assert repeated["status"] == "reused"
    assert repeated["dataset_dir"] == first["dataset_dir"]
    v2 = snapshot([make_clip()])
    v2["batch"]["export_rules_version"] = "video-cleaning-export-v2"
    _, upgraded = export(tmp_path, v2)
    assert upgraded["status"] == "created"
    assert upgraded["dataset_dir"] != first["dataset_dir"]
    upgraded_manifest = read_json(Path(upgraded["dataset_dir"]) / "manifest.json")
    assert upgraded_manifest["batch"]["export_rules_version"] == "video-cleaning-export-v2"
    assert verify_managed_dataset(Path(upgraded["dataset_dir"]))["passed"] is True
    unchanged = read_json(Path(first["dataset_dir"]) / "manifest.json")
    assert unchanged["files"] == old_inventory
    assert verify_managed_dataset(Path(first["dataset_dir"]))["passed"] is True


def test_corrupt_existing_package_is_rejected(tmp_path):
    output, first = export(tmp_path, snapshot([make_clip()]))
    summary = Path(first["dataset_dir"]) / "reports/summary.json"
    summary.write_text("{}\n")
    with pytest.raises(ValueError, match="managed_bundle_corrupt"):
        export_managed_dataset(snapshot([make_clip()]), output, POLICY,
                               review_resources(tmp_path))


def test_partial_batch_exports_only_current_valid_clips(tmp_path):
    clips = [make_clip(SHA_A, 30), make_clip(SHA_B, 30, scale_status="unverified")]
    sources = [{"sample_id": "video_1", "path": "/input/a.mp4", "sha256": SHA_A},
               {"sample_id": "video_2", "path": "/input/b.mp4", "sha256": SHA_B}]
    inputs = [{"sample_id": "video_1",
               "source": {"sha256": SHA_A, "origin_name": "a.mp4"},
               "status": "succeeded", "reasons": [],
               "stages": {name: {"execution": "succeeded"} for name in STAGE_ORDER}},
              {"sample_id": "video_2",
               "source": {"sha256": SHA_B, "origin_name": "b.mp4"},
               "status": "rejected", "reasons": ["unverified_scale"],
               "stages": {"vipe": {"execution": "failed",
                                   "reason": "unverified_scale"}}}]
    output, result = export(tmp_path, snapshot(clips, sources, inputs,
                                               processing_complete=False))
    assert result["counts"]["clips"] == 1
    assert result["counts"]["samples"] > 0
    assert result["processing_complete"] is False
    dataset = read_json(Path(result["dataset_dir"]) / "reports/summary.json")
    assert {row["sample_id"] for row in dataset["inputs"]} == {"video_1", "video_2"}
    verification = verify_managed_dataset(Path(result["dataset_dir"]))
    assert verification["passed"] is True
    assert verification["processing_complete"] is False


def test_zero_windows_exports_reports_with_nonzero_exit(tmp_path):
    from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
        managed_exit_code,
    )
    output, result = export(tmp_path, snapshot([make_clip(count=10)]))
    assert result["counts"]["samples"] == 0
    assert result["training_candidate_available"] is False
    assert managed_exit_code(result) == 1
    dataset_dir = Path(result["dataset_dir"])
    assert (dataset_dir / "reports/summary.json").is_file()
    assert verify_managed_dataset(dataset_dir)["passed"] is True


def test_pure_export_never_calls_models(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("model path called")

    monkeypatch.setattr("subprocess.run", forbidden)
    monkeypatch.setattr("subprocess.Popen", forbidden)
    output, result = export(tmp_path, snapshot([make_clip()]))
    assert result["status"] == "created"
    assert verify_managed_dataset(Path(result["dataset_dir"]))["passed"] is True


def test_appending_decisions_keeps_verification_valid(tmp_path):
    _, result = export(tmp_path, snapshot([make_clip()]))
    bundle = Path(result["dataset_dir"])
    clip = read_json(bundle / "training/dataset.json")["clips"][0]
    append_managed_review(bundle, {
        "request_id": "req_1", "dataset_id": read_json(bundle / "manifest.json")["dataset_id"],
        "target_kind": "clip", "clip_id": clip["clip_id"], "decision": "keep",
        "reviewer": "tester", "comment": ""})
    assert verify_managed_dataset(bundle)["passed"] is True


def test_corrupt_training_array_fails_verification(tmp_path):
    _, result = export(tmp_path, snapshot([make_clip()]))
    bundle = Path(result["dataset_dir"])
    manifest = read_json(bundle / "training/dataset.json")
    depth = bundle / "training" / manifest["clips"][0]["files"]["depth"]
    np.save(depth, np.zeros((3, 4, 5), dtype=np.float32))
    verification = verify_managed_dataset(bundle)
    assert verification["passed"] is False
    assert verification["errors"]


def test_unlisted_file_fails_verification(tmp_path):
    _, result = export(tmp_path, snapshot([make_clip()]))
    bundle = Path(result["dataset_dir"])
    (bundle / "reports/stray.json").write_text("{}\n")
    verification = verify_managed_dataset(bundle)
    assert verification["passed"] is False
    assert any("unlisted_file" in error for error in verification["errors"])


def test_verification_cross_checks_frame_time_mapping(tmp_path):
    _, result = export(tmp_path, snapshot([make_clip()]))
    bundle = Path(result["dataset_dir"])
    training = read_json(bundle / "training/dataset.json")
    relative = training["clips"][0]["files"]["samples"]
    samples_path = bundle / "training" / relative
    with np.load(samples_path, allow_pickle=False) as samples:
        payload = {key: samples[key] for key in samples.files}
    payload["timestamps"] = payload["timestamps"].copy()
    payload["timestamps"][0, 0] += 1.0
    np.savez_compressed(samples_path, **payload)
    for row in training["files"]:
        if row["path"] == relative:
            row["size"] = samples_path.stat().st_size
            row["sha256"] = sha256(samples_path)
    atomic_json(bundle / "training/dataset.json", training)
    manifest = read_json(bundle / "manifest.json")
    manifest["training"]["manifest_sha256"] = sha256(bundle / "training/dataset.json")
    atomic_json(bundle / "manifest.json", manifest)
    verification = verify_managed_dataset(bundle)
    assert verification["passed"] is False
    assert any("sample_timestamps_mismatch" in error
               for error in verification["errors"])


def test_color_switch_creates_new_version_and_keeps_frame_identity(tmp_path):
    import cv2

    video = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    assert writer.isOpened()
    for index in range(30):
        writer.write(np.full((48, 64, 3), (20 + index, 100, 200), dtype=np.uint8))
    writer.release()
    video_sha = sha256(video)
    clip = make_clip(sha=video_sha)
    payload = snapshot([clip], sources=[{"sample_id": "video_1",
                                         "path": str(video), "sha256": video_sha}])
    output = tmp_path / "output"
    resources = review_resources(tmp_path)
    plain = export_managed_dataset(payload, output, POLICY, resources)
    color = export_managed_dataset(payload, output,
                                   dict(POLICY, export_color=True), resources)
    assert color["dataset_id"] != plain["dataset_id"]
    assert color["dataset_dir"] != plain["dataset_dir"]
    color_training = read_json(Path(color["dataset_dir"]) / "training/dataset.json")
    plain_training = read_json(Path(plain["dataset_dir"]) / "training/dataset.json")
    assert color_training["clips"][0]["files"]["color"].endswith("color.npy")
    assert "color" not in plain_training["clips"][0]["files"]
    color_array = np.load(Path(color["dataset_dir"]) / "training"
                          / color_training["clips"][0]["files"]["color"])
    assert color_array.dtype == np.uint8
    assert abs(int(color_array[0, 0, 0, 0]) - 200) <= 15
    assert abs(int(color_array[1, 0, 0, 2]) - 21) <= 15
    assert verify_managed_dataset(Path(color["dataset_dir"]))["passed"] is True
