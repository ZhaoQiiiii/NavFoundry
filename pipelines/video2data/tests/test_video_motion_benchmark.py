"""算法验证脚本的资源身份检查；preflight 不触达模型。"""
import json
from pathlib import Path

import numpy as np
import pytest

from video2data.common.storage.local import atomic_json, sha256
from video2data.scripts.validation import benchmark_video_motion as benchmark


def write_manifest(directory, samples, vipe=None, **extra):
    payload = dict(schema_version="video-motion-benchmark-v1", samples=samples, vipe=vipe or {}, **extra)
    path = directory / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def flagged_executable(directory):
    """Executable that leaves a marker when anything actually runs it."""
    marker = directory / "executed.marker"
    path = directory / "vipe"
    path.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path, marker


def weights_file(directory):
    path = directory / "weights.json"
    path.write_text(json.dumps({"files": {"model.bin": "0" * 64}}), encoding="utf-8")
    return path


def test_preflight_records_samples_without_running_the_model(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"bounded fixture bytes")
    executable, marker = flagged_executable(tmp_path)
    manifest = write_manifest(
        tmp_path,
        [
            {"sample_id": "present", "source_kind": "real", "video": str(video)},
            {"sample_id": "missing", "source_kind": "generated", "video": str(tmp_path / "absent.mp4")},
        ],
        {"executable": str(executable), "commit": "abc123", "weights_manifest": str(weights_file(tmp_path))},
    )

    report = benchmark.run_preflight(manifest, tmp_path / "output")

    assert report["mode"] == "preflight"
    assert report["inference_run"] is False
    assert report["ok"] is True
    rows = {row["sample_id"]: row for row in report["samples"]}
    assert rows["present"]["video"]["exists"] is True
    assert rows["present"]["video"]["sha256"] == sha256(video)
    assert rows["present"]["preflight"]["missing"] == []
    assert rows["missing"]["video"]["exists"] is False
    assert "video_missing" in rows["missing"]["preflight"]["missing"]
    assert report["environment"]["vipe"]["identity_complete"] is True
    assert not marker.exists()
    assert (tmp_path / "output" / "benchmark_report.json").is_file()


def test_preflight_lists_incomplete_vipe_identity(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fixture")
    manifest = write_manifest(tmp_path, [{"sample_id": "one", "source_kind": "unknown", "video": str(video)}])

    report = benchmark.run_preflight(manifest, tmp_path / "output")

    assert report["ok"] is False
    missing = report["environment"]["vipe"]["missing"]
    assert "vipe_executable_missing" in missing
    assert "vipe_commit_missing" in missing
    assert "vipe_weights_manifest_missing" in missing


def test_manifest_rejects_duplicate_and_relative_identities(tmp_path):
    manifest = write_manifest(
        tmp_path,
        [
            {"sample_id": "dup", "source_kind": "real", "video": "/abs/a.mp4"},
            {"sample_id": "dup", "source_kind": "real", "video": "/abs/b.mp4"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate_sample_id"):
        benchmark.load_manifest(manifest)

    manifest = write_manifest(tmp_path, [{"sample_id": "one", "source_kind": "real", "video": "relative.mp4"}])
    with pytest.raises(ValueError, match="video_path_must_be_absolute"):
        benchmark.load_manifest(manifest)


def test_bounded_frame_range_caps_duration_and_keeps_one_frame():
    pts = [0.0, 0.5, 1.0, 1.5, 2.0]
    assert benchmark.bounded_frame_range(pts, max_seconds=1.1) == (0, 3)
    assert benchmark.bounded_frame_range([0.0, 2.0], max_seconds=0.1) == (0, 1)


def test_compare_reports_requires_the_same_frozen_manifest(tmp_path):
    manifest_hash = {"sha256": "a" * 64}
    baseline = {"manifest": manifest_hash, "samples": [
        {"sample_id": "one", "run": {"status": "succeeded", "pose_count": 2, "seconds": 1.0}}]}
    candidate = {"manifest": manifest_hash, "samples": [
        {"sample_id": "one", "run": {"status": "succeeded", "pose_count": 4, "seconds": 0.5}}]}
    atomic_json(tmp_path / "baseline.json", baseline)
    atomic_json(tmp_path / "candidate.json", candidate)
    comparison = benchmark.compare_reports(tmp_path / "baseline.json", tmp_path / "candidate.json")
    assert comparison["same_manifest"] is True
    assert comparison["samples"][0]["baseline_pose_count"] == 2
    assert comparison["samples"][0]["candidate_pose_count"] == 4
    assert comparison["status"] == "observed"

    atomic_json(tmp_path / "other.json", dict(candidate, manifest={"sha256": "b" * 64}))
    with pytest.raises(ValueError, match="benchmark_manifest_mismatch"):
        benchmark.compare_reports(tmp_path / "baseline.json", tmp_path / "other.json")


def test_trajectory_errors_math_is_recovered_by_umeyama_alignment():
    reference = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 1.0]])
    angle = np.deg2rad(30)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle), 0],
                           [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    estimate = reference @ rotation.T + np.asarray([4.0, -2.0, 1.0])
    aligned = benchmark.trajectory_errors(reference, estimate, alignment="umeyama")
    assert aligned["ate_rmse"] == pytest.approx(0.0, abs=1e-9)
    assert aligned["rpe_translation_rmse"] == pytest.approx(0.0, abs=1e-9)
    unaligned = benchmark.trajectory_errors(reference, estimate, alignment="none")
    assert unaligned["ate_rmse"] > 1.0


def test_summarize_derived_reports_coverage_and_unevaluated_items(tmp_path):
    atomic_json(tmp_path / "report.json", {"counts": {"valid_windows": 2}, "seconds": 1.5})
    atomic_json(tmp_path / "eligibility.json", {"samples": [{
        "profiles": {"wam_camera_motion_native_v1": {"candidate": True, "eligible": False},
                     "video_pretrain": {"candidate": True, "eligible": True}},
        "windows": ["w1", "w2"], "tasks": ["t1"]}]})
    summary = benchmark.summarize_derived(tmp_path)
    assert summary["windows"] == 2 and summary["tasks"] == 1
    assert summary["profiles"]["video_pretrain"]["eligible"] == 1
    assert summary["human_review_burden"] == {"windows": 2, "tasks": 1}
    assert summary["training_benefit"] == "not_evaluated"


def test_run_skips_inference_without_gpu(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fixture")
    executable, marker = flagged_executable(tmp_path)
    manifest = write_manifest(
        tmp_path,
        [{"sample_id": "one", "source_kind": "real", "video": str(video)}],
        {"executable": str(executable), "commit": "abc123", "weights_manifest": str(weights_file(tmp_path))},
    )
    monkeypatch.setattr(benchmark, "probe_gpu", lambda: {"available": False, "reason": "nvidia_smi_unavailable"})

    report = benchmark.run_benchmark(manifest, tmp_path / "output")

    assert report["mode"] == "run"
    assert report["samples"][0]["run"]["status"] == "skipped_gpu_unavailable"
    assert not marker.exists()


def test_model_command_uses_existing_vipe_entry():
    command = benchmark.model_command(
        {"python": "/usr/bin/python3"}, Path("clip.mp4"), Path("out"))
    entry = Path(command[1])
    assert entry.is_file()
    assert entry.as_posix().endswith(
        "pipelines/video2data/core/stages/vipe/vipe_entry.py")
