"""Managed profile CLI/preflight: legacy path unchanged, no old WAM/VLA derivation."""
import json
from pathlib import Path

import pytest

from video2data.shared.storage.local import read_json
from video2data.core.pipeline.dataset_bundle import (
    managed_exit_code,
    validate_managed_preflight,
)

RUN_ID = "11111111-1111-1111-1111-111111111111"


def runtime_config():
    return {
        "parameters": {"segmentation_strategy": "hybrid"},
        "vipe": {"artifact_mode": "depth_pose", "executable": "vipe",
                 "python": "/opt/vipe/bin/python"},
        "gpu_enabled": True,
    }


def test_fixed_strategy_fails_preflight():
    assert validate_managed_preflight(runtime_config()) is True
    fixed = runtime_config()
    fixed["parameters"]["segmentation_strategy"] = "fixed"
    with pytest.raises(ValueError, match="managed_profile_requires_scene_strategy"):
        validate_managed_preflight(fixed)
    pose_only = runtime_config()
    pose_only["vipe"].pop("artifact_mode")
    with pytest.raises(ValueError, match="managed_profile_requires_depth_pose"):
        validate_managed_preflight(pose_only)
    no_python = runtime_config()
    no_python["vipe"].pop("python")
    with pytest.raises(ValueError, match="managed_profile_requires_vipe_python"):
        validate_managed_preflight(no_python)


def test_managed_preflight_accepts_explicit_vipe_gpus():
    config = runtime_config()
    config["vipe"].update({"gpus": [0, 1], "workers_per_gpu": 1,
                           "inference_long_edge": 512,
                           "min_free_memory_mb": 4096})
    assert validate_managed_preflight(config) is True


def test_managed_defaults_long_edge_to_512():
    from video2data.core.pipeline.dataset_bundle import (
        apply_managed_vipe_defaults,
    )
    config = runtime_config()
    normalized = apply_managed_vipe_defaults(config)
    assert normalized is not config
    assert normalized["vipe"]["inference_long_edge"] == 512
    assert "inference_long_edge" not in config["vipe"]
    assert normalized["vipe"]["min_free_memory_mb"] == 4096
    assert "min_free_memory_mb" not in config["vipe"]


def test_managed_explicit_zero_disables_scaling():
    from video2data.core.pipeline.dataset_bundle import (
        apply_managed_vipe_defaults,
    )
    config = runtime_config()
    config["vipe"]["inference_long_edge"] = 0
    config["vipe"]["min_free_memory_mb"] = 0
    normalized = apply_managed_vipe_defaults(config)
    assert normalized["vipe"]["inference_long_edge"] == 0
    assert normalized["vipe"]["min_free_memory_mb"] == 0


def test_managed_preflight_rejects_invalid_vipe_runtime_config():
    for key, value, error in [
        ("gpus", [], "invalid_vipe_gpus"),
        ("gpus", "auto", "invalid_vipe_gpus"),
        ("gpus", [0, 0], "duplicate_vipe_gpu"),
        ("workers_per_gpu", 0, "invalid_vipe_workers_per_gpu"),
        ("inference_long_edge", 32, "invalid_inference_long_edge"),
        ("inference_long_edge", "512", "invalid_inference_long_edge"),
        ("min_free_memory_mb", -1, "invalid_min_free_memory"),
        ("min_free_memory_mb", "4096", "invalid_min_free_memory"),
    ]:
        config = runtime_config()
        config["vipe"][key] = value
        with pytest.raises(ValueError, match=error):
            validate_managed_preflight(config)
    ambiguous = runtime_config()
    ambiguous["vipe"].update({"gpu": 0, "gpus": [0]})
    with pytest.raises(ValueError, match="ambiguous_vipe_gpu_config"):
        validate_managed_preflight(ambiguous)


def test_managed_exit_codes():
    assert managed_exit_code({"ok": False}) == 2
    assert managed_exit_code({"ok": True, "processing_complete": False,
                              "sequence_available": True}) == 1
    assert managed_exit_code({"ok": True, "processing_complete": True,
                              "sequence_available": False}) == 1
    assert managed_exit_code({"ok": True, "processing_complete": True,
                              "sequence_available": True}) == 0
    assert managed_exit_code({"ok": True, "processing_complete": True}) == 1
    assert managed_exit_code({"ok": True, "data_format": "legacy-format",
                              "processing_complete": True,
                              "counts": {"samples": 1}}) == 1


def test_removed_legacy_modules_are_not_importable():
    import importlib.util

    for name in (
            "video2data.core.stages.export.candidate_bundle",
            "video2data.core.stages.export.candidate_bundle_contract",
            "video2data.core.stages.export.candidate_reader",
            "video2data.core.stages.export.wam_dataset",
            "video2data.shared.tasks.segmentation.wam_windows",
            "video2data.shared.tasks.evaluation.manifest_validate.candidate_bundle"):
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            spec = None
        assert spec is None


def test_legacy_cli_flags_are_rejected():
    from video2data.scripts.entrypoints import run_video_dataset as cli

    for flag in ("--runtime-config", "--derivation-config",
                 "--export-config", "--output-profile"):
        with pytest.raises(SystemExit) as raised:
            cli.main([flag, "value"])
        assert raised.value.code == 2


def test_managed_cli_requires_config(tmp_path, capsys):
    from video2data.scripts.entrypoints import run_video_dataset as cli

    code = cli.main(["--work-root", str(tmp_path / "work")])
    assert code == 2
    assert json.loads(capsys.readouterr().out.strip())["error"] \
        == "config_required"


def test_managed_cli_passes_config_and_overlays(tmp_path, monkeypatch, capsys):
    from video2data.scripts.entrypoints import run_video_dataset as cli

    config = tmp_path / "site.yaml"
    config.write_text("profile: zero-foundry\n", encoding="utf-8")
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("run: {}\n", encoding="utf-8")
    captured = {}

    def run_from_config(args):
        captured["config"] = args.config
        captured["overlays"] = args.config_overlays
        return {"ok": True, "processing_complete": True,
                "sequence_available": True}

    monkeypatch.setattr(cli, "run_from_config", run_from_config)
    code = cli.main(["--config", str(config),
                     "--config-overlay", str(overlay)])
    assert code == 0
    assert captured == {"config": str(config),
                        "overlays": [str(overlay)]}
    assert json.loads(capsys.readouterr().out.strip())["ok"] is True


def test_managed_entrypoint_does_not_import_deleted_modules():
    import os
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from video2data.core.pipeline import dataset_bundle\n"
        "assert 'video2data.core.stages.export.candidate_bundle' "
        "not in sys.modules\n"
        "assert 'video2data.core.stages.export.wam_dataset' "
        "not in sys.modules\n"
    )
    env = dict(os.environ,
               PYTHONPATH=str(Path(__file__).resolve().parents[5] / "pipelines"))
    subprocess.run([sys.executable, "-c", code],
                   cwd=Path(__file__).resolve().parents[5],
                   env=env, check=True)


def test_export_cli_prints_sequence_data_format(tmp_path, monkeypatch, capsys):
    from video2data.scripts.entrypoints import export_managed_dataset as cli

    config = tmp_path / "export.json"
    config.write_text('{"data_format": "sequence"}')
    captured = {}

    def fake_export(processing_root, run_id, output_root, policy):
        captured["policy"] = policy
        return {"ok": True, "data_format": "sequence",
                "processing_complete": True, "sequence_available": False,
                "counts": {"inputs": 1, "videos": 1,
                           "sequences": 0, "frames": 0}}

    monkeypatch.setattr(cli, "export_run", fake_export)
    code = cli.main(["export", "--processing-root", str(tmp_path),
                     "--run-id", RUN_ID, "--output-root", str(tmp_path / "out"),
                     "--config", str(config)])
    assert code == 1
    assert captured["policy"]["data_format"] == "sequence"
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed["data_format"] == "sequence"
    assert printed["sequence_available"] is False


def test_collect_video_inputs_dedupes_by_content_and_enforces_batch_limit(tmp_path):
    import shutil

    import cv2
    import numpy as np

    from video2data.core.stages.register.input import (
        collect_video_inputs,
        input_videos,
    )

    template_path = (Path(__file__).resolve().parents[5]
                     / "pipelines/video2data/shared/configs/base.yaml")
    from video2data.shared.configs.sections import load_video_template
    template = load_video_template(template_path)
    template["batch_limit"] = 2

    def make_video(path, color):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
        assert writer.isOpened()
        for _ in range(3):
            writer.write(np.full((48, 64, 3), color, dtype=np.uint8))
        writer.release()

    first = tmp_path / "first.mp4"
    duplicate = tmp_path / "duplicate.mp4"
    other = tmp_path / "other.mp4"
    make_video(first, (0, 0, 255))
    shutil.copyfile(first, duplicate)
    make_video(other, (0, 255, 0))
    config = collect_video_inputs([first, duplicate, other], template,
                                  tmp_path / "work")
    assert len(config["inputs"]) == 2
    shared = next(row for row in config["inputs"] if len(row["aliases"]) == 2)
    assert set(shared["aliases"]) == {str(first.resolve()), str(duplicate.resolve())}
    with pytest.raises(ValueError, match="batch_limit_exceeded"):
        collect_video_inputs([first, other], {**template, "batch_limit": 1},
                             tmp_path / "work")

    input_dir = tmp_path / "inputs"
    nested = input_dir / "nested"
    nested.mkdir(parents=True)
    shutil.copyfile(other, input_dir / "top.mp4")
    shutil.copyfile(other, nested / "hidden.mp4")
    assert input_videos(input_dir) == [input_dir / "top.mp4"]


def test_managed_run_snapshot_uses_current_run_receipts(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from video2data.shared.storage.local import atomic_json, sha256
    from video2data.core.stages.vipe.vipe_depth_entry import (
        write_prediction,
    )
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    sha = "a" * 64
    run = tmp_path / "runs" / RUN_ID
    shot_dir = run / "artifacts/video_1/vipe/shot"
    shot_dir.mkdir(parents=True)
    count = 30
    times = np.arange(count, dtype=float) / 10.0
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.5 * times
    write_prediction(shot_dir / "prediction",
                     iter([(index, np.full((4, 5), 2.0, dtype=np.float32))
                           for index in range(count)]),
                     times, np.arange(count), poses)
    prediction_manifest = shot_dir / "prediction/prediction.json"
    row = {"sample_id": "video_1",
           "source": {"sha256": sha, "path": "/input/a.mp4", "kind": "video"},
           "register": {"execution": "succeeded"},
           "quality": {"execution": "succeeded", "readable": True,
                       "frame_count": count, "pts": times.tolist()},
           "analysis": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/analysis",
                        "windows": [{"window_id": "window_1", "start_frame": 0,
                                     "end_frame_exclusive": count, "shot_start": 0}]},
           "vipe": {"execution": "succeeded", "artifact_dir": "artifacts/video_1/vipe/shot",
                    "shots": [{"execution": "succeeded",
                               "analysis_window_id": "window_1",
                               "start_frame": 0, "end_frame_exclusive": count,
                               "prediction_manifest": "prediction/prediction.json",
                               "prediction_manifest_sha256": sha256(prediction_manifest)}]}}
    atomic_json(run / "results.json", [row])
    config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                          "sha256": sha, "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "parameters": {"segmentation_strategy": "hybrid"},
              "vipe": {"artifact_mode": "depth_pose", "commit": "abc"},
              "gpu_enabled": True}
    workflow = SimpleNamespace(run=run, config=config, id="run_1",
                               code_hash="e" * 64)
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(workflow, verification,
                                    {"export_color": False, "max_gap_factor": 1.5})
    assert snapshot["processing_complete"] is True
    assert snapshot["batch"]["failure_state"] == "none"
    assert snapshot["batch"]["export_rules_version"] == "sequence-export"
    assert snapshot["batch"]["code_sha256"] == "e" * 64
    assert snapshot["reports"]["inputs"][0]["status"] == "succeeded"
    assert len(snapshot["clips"]) == 1
    clip = snapshot["clips"][0]
    assert clip["source_frame_range"] == [0, count]
    assert clip["depth"].shape == (count, 4, 5)
    assert clip["scale_status"] == "predicted_metric"
    assert clip["geometry_status"] in {"needs_review", "checked"}
    assert clip["sequence_id"].startswith("sequence_")

    receipt = {
        "transform": "full_image_resize",
        "source_size": [48, 64],
        "depth_size": [4, 5],
        "intrinsics_space": "depth_pixels",
        "verified": True,
        "evidence": "snapshot receipt",
    }
    manifest = read_json(prediction_manifest)
    manifest["image_geometry"] = receipt
    atomic_json(prediction_manifest, manifest)
    row["vipe"]["shots"][0]["prediction_manifest_sha256"] = sha256(
        prediction_manifest)
    atomic_json(run / "results.json", [row])
    sequence_snapshot = managed_run_snapshot(
        workflow, verification,
        {"export_color": False, "data_format": "sequence"})
    assert sequence_snapshot["batch"]["export_rules_version"] == "sequence-export"
    assert sequence_snapshot["clips"][0]["image_geometry"] == receipt

    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "config.json", config)
    atomic_json(run / "state.json", {"run_id": RUN_ID, "execution": "succeeded"})
    atomic_json(run / "reports/sequence_verification.json",
                {"cpu_processing_passed": True, "blocked_stages": [],
                 "failed_stages": [], "model_verification": {"passed": True},
                 "errors": [], "passed": True, "processing_complete": True})
    from video2data.scripts.entrypoints.export_managed_dataset import export_run
    result = export_run(tmp_path, RUN_ID, tmp_path / "output",
                        {"export_color": False, "max_gap_factor": 1.5})
    assert result["status"] == "created"
    assert result["data_format"] == "sequence"
    assert result["counts"]["sequences"] == 1
    index = read_json(Path(result["dataset_dir"]) / "dataset.json")
    assert index["counts"]["sequences"] == 1
    assert not (Path(result["dataset_dir"]) / "training").exists()
    from video2data.core.verify.sequence_bundle import (
        verify_sequence_dataset,
    )
    assert verify_sequence_dataset(Path(result["dataset_dir"]))["passed"] is True


def _run_dir(tmp_path, rows=None, state=None):
    from types import SimpleNamespace

    from video2data.shared.storage.local import atomic_json

    run = tmp_path / "runs" / "run_1"
    run.mkdir(parents=True)
    if rows is not None:
        atomic_json(run / "results.json", rows)
    if state is not None:
        atomic_json(run / "state.json", state)
    return SimpleNamespace(run=run, config={}, id="run_1", code_hash="e" * 64)


def _stage_row(sample_id, sha, vipe_execution="succeeded", quality=None):
    row = {"sample_id": sample_id,
           "source": {"sha256": sha, "path": "/input/x.mp4", "kind": "video"},
           "register": {"execution": "succeeded"},
           "quality": quality or {"execution": "succeeded", "readable": True,
                                  "status": "passed", "frame_count": 30,
                                  "pts": [index / 10.0 for index in range(30)]},
           "analysis": {"execution": "succeeded",
                        "artifact_dir": "artifacts/x/analysis", "windows": []},
           "vipe": {"execution": vipe_execution,
                    "artifact_dir": "artifacts/x/vipe", "shots": []}}
    if vipe_execution != "succeeded":
        row["vipe"]["reason"] = "vipe_process_failed"
    return row


def test_partial_vipe_failure_marks_processing_incomplete(tmp_path):
    from video2data.core.pipeline.dataset_bundle import managed_exit_code
    from video2data.core.export.snapshot import managed_run_snapshot

    sha_a, sha_b = "a" * 64, "b" * 64
    workflow = _run_dir(tmp_path, rows=[
        _stage_row("video_1", sha_a, "succeeded"),
        _stage_row("video_2", sha_b, "failed")])
    workflow.config = {"inputs": [
        {"sample_id": "video_1", "path": "/input/a.mp4", "sha256": sha_a,
         "kind": "video", "aliases": ["/input/a.mp4"]},
        {"sample_id": "video_2", "path": "/input/b.mp4", "sha256": sha_b,
         "kind": "video", "aliases": ["/input/b.mp4"]}],
        "vipe": {"artifact_mode": "depth_pose"}}
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(workflow, verification, {})
    statuses = {row["sample_id"]: row["status"] for row in snapshot["reports"]["inputs"]}
    assert statuses == {"video_1": "succeeded", "video_2": "failed"}
    assert snapshot["processing_complete"] is False
    assert snapshot["batch"]["failure_state"] == "partial"
    assert managed_exit_code({"ok": True,
                              "processing_complete": snapshot["processing_complete"],
                              "counts": {"samples": 0}}) == 1


def _windowed_vipe_workflow(tmp_path, first_mode="succeeded", first_indices=None):
    from types import SimpleNamespace

    import numpy as np

    from video2data.shared.storage.local import atomic_json, sha256
    from video2data.core.stages.vipe.vipe_depth_entry import (
        write_prediction,
    )

    sha = "a" * 64
    run = tmp_path / "runs" / "run_1"
    vipe_root = run / "artifacts/video_1/vipe"
    vipe_root.mkdir(parents=True)
    count = 30
    times = np.arange(count, dtype=float) / 10.0
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.5 * times

    def write(window_id, indices, with_intrinsics=False):
        directory = vipe_root / window_id
        intrinsics = None
        if with_intrinsics:
            intrinsics = np.tile(np.array([[100.0, 0.0, 32.0],
                                           [0.0, 100.0, 24.0],
                                           [0.0, 0.0, 1.0]]),
                                 (len(indices), 1, 1))
        write_prediction(directory / "prediction",
                         iter([(offset, np.full((4, 5), 2.0, dtype=np.float32))
                               for offset in range(len(indices))]),
                         times[indices], indices, poses[indices],
                         intrinsics=intrinsics)
        return directory / "prediction/prediction.json"

    indices_1 = np.arange(0, 15) if first_indices is None else np.asarray(first_indices)
    manifest_1 = write("window_1", indices_1,
                       with_intrinsics=first_mode == "geometry_rejected")
    manifest_2 = write("window_2", np.arange(15, 30))
    shot_1 = {"execution": "succeeded", "analysis_window_id": "window_1",
              "start_frame": 0, "end_frame_exclusive": 15,
              "prediction_manifest": "window_1/prediction/prediction.json",
              "prediction_manifest_sha256": sha256(manifest_1)}
    shot_2 = {"execution": "failed", "analysis_window_id": "window_2",
              "start_frame": 15, "end_frame_exclusive": 30,
              "reason": "pose_homogeneous_or_focal_invalid"}
    if first_mode == "failed":
        shot_1 = {"execution": "failed", "analysis_window_id": "window_1",
                  "start_frame": 0, "end_frame_exclusive": 15,
                  "reason": "pose_homogeneous_or_focal_invalid"}
    elif first_mode == "missing_manifest":
        shot_1["prediction_manifest"] = "window_1/prediction/missing.json"
    elif first_mode == "hash_mismatch":
        shot_1["prediction_manifest_sha256"] = "0" * 64
    row = {"sample_id": "video_1",
           "source": {"sha256": sha, "path": "/input/a.mp4", "kind": "video"},
           "register": {"execution": "succeeded"},
           "quality": {"execution": "succeeded", "readable": True,
                       "frame_count": count, "pts": times.tolist()},
           "analysis": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/analysis",
                        "windows": [
                            {"window_id": "window_1", "start_frame": 0,
                             "end_frame_exclusive": 15, "shot_start": 0},
                            {"window_id": "window_2", "start_frame": 15,
                             "end_frame_exclusive": 30, "shot_start": 15}]},
           "vipe": {"execution": "failed",
                    "artifact_dir": "artifacts/video_1/vipe",
                    "reason": "pose_homogeneous_or_focal_invalid",
                    "shots": [shot_1, shot_2]}}
    atomic_json(run / "results.json", [row])
    config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                          "sha256": sha, "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "parameters": {"segmentation_strategy": "hybrid"},
              "vipe": {"artifact_mode": "depth_pose", "commit": "abc"},
              "gpu_enabled": True}
    workflow = SimpleNamespace(run=run, config=config, id="run_1",
                               code_hash="e" * 64)
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    return workflow, verification


def test_failed_vipe_sample_keeps_verified_successful_windows(tmp_path):
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    workflow, verification = _windowed_vipe_workflow(tmp_path)
    snapshot = managed_run_snapshot(workflow, verification, {})
    assert [clip["analysis_window_id"] for clip in snapshot["clips"]] == ["window_1"]
    assert snapshot["clips"][0]["source_frame_range"] == [0, 15]
    entry = snapshot["reports"]["inputs"][0]
    assert entry["status"] == "failed"
    assert entry["reasons"] == ["pose_homogeneous_or_focal_invalid"]
    assert snapshot["processing_complete"] is False
    assert snapshot["batch"]["failure_state"] == "partial"
    results = snapshot["reports"]["stages"]["vipe"]["results"]
    assert {(item["analysis_window_id"], item["execution"], item["reason"])
            for item in results} == {
        ("window_1", "succeeded", None),
        ("window_2", "failed", "pose_homogeneous_or_focal_invalid")}


@pytest.mark.parametrize("mode,indices,expected_reason", [
    ("failed", None, "pose_homogeneous_or_focal_invalid"),
    ("missing_manifest", None, "prediction_manifest_missing"),
    ("hash_mismatch", None, "prediction_manifest_hash_mismatch"),
    ("geometry_rejected", list(range(15, 30)), None),
])
def test_window_level_gate_skips_unverifiable_predictions(
        tmp_path, mode, indices, expected_reason):
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    workflow, verification = _windowed_vipe_workflow(tmp_path, mode, indices)
    snapshot = managed_run_snapshot(workflow, verification, {})
    assert snapshot["clips"] == []
    results = snapshot["reports"]["stages"]["vipe"]["results"]
    first = next(item for item in results if item["analysis_window_id"] == "window_1")
    if mode == "geometry_rejected":
        assert first["reason"]
        rejection = snapshot["reports"]["geometry_rejections"][0]
        assert rejection["analysis_window_id"] == "window_1"
        assert rejection["checks"]["rejected"] == 1
    else:
        assert first["reason"] == expected_reason


def test_single_frame_tail_is_not_exported_or_used_as_evidence(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from video2data.shared.storage.local import atomic_json, sha256
    from video2data.core.stages.vipe.vipe_depth_entry import (
        write_prediction,
    )
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    sha = "a" * 64
    run = tmp_path / "runs" / "run_1"
    shot_dir = run / "artifacts/video_1/vipe/shot"
    shot_dir.mkdir(parents=True)
    indices = np.asarray([0, 1, 2, 3, 5])
    times = indices.astype(float) / 10.0
    poses = np.tile(np.eye(4), (len(indices), 1, 1))
    write_prediction(shot_dir / "prediction",
                     iter([(offset, np.full((4, 5), 2.0, dtype=np.float32))
                           for offset in range(len(indices))]),
                     times, indices, poses)
    manifest = shot_dir / "prediction/prediction.json"
    row = {"sample_id": "video_1",
           "source": {"sha256": sha, "path": "/input/a.mp4", "kind": "video"},
           "register": {"execution": "succeeded"},
           "quality": {"execution": "succeeded", "readable": True,
                       "frame_count": 6,
                       "pts": (np.arange(6) / 10.0).tolist()},
           "analysis": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/analysis",
                        "windows": [{"window_id": "window_1", "start_frame": 0,
                                     "end_frame_exclusive": 6, "shot_start": 0}]},
           "vipe": {"execution": "succeeded",
                    "artifact_dir": "artifacts/video_1/vipe/shot",
                    "shots": [{"execution": "succeeded",
                               "analysis_window_id": "window_1",
                               "start_frame": 0, "end_frame_exclusive": 6,
                               "prediction_manifest": "prediction/prediction.json",
                               "prediction_manifest_sha256": sha256(manifest)}]}}
    atomic_json(run / "results.json", [row])
    config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                          "sha256": sha, "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "vipe": {"artifact_mode": "depth_pose"}}
    workflow = SimpleNamespace(run=run, config=config, id="run_1",
                               code_hash="e" * 64)
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(workflow, verification, {})
    assert [clip["source_frame_range"] for clip in snapshot["clips"]] == [[0, 4]]
    assert snapshot["reports"]["segment_rejections"] == [
        {"sample_id": "video_1", "analysis_window_id": "window_1",
         "start_frame": 5, "end_frame_exclusive": 6, "reason": "too_short"}]
    previews = [item["source_frame_range"] for item in snapshot["reports"]["evidence"]
                if item.get("kind") == "preview"]
    assert previews == []


def test_combined_cleaning_regressions_export_one_verified_window(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from video2data.shared.storage.local import atomic_json, sha256
    from video2data.core.stages.vipe.vipe_depth_entry import (
        write_prediction,
    )
    from video2data.core.export.reports.managed_reports import (
        _copy_evidence,
    )
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    sha = "a" * 64
    run = tmp_path / "runs" / "run_1"
    analysis_dir = run / "artifacts/video_1/analysis"
    analysis_dir.mkdir(parents=True)
    (analysis_dir / "boundary_0000029.jpg").write_bytes(b"before-cut")
    (analysis_dir / "boundary_0000030.jpg").write_bytes(b"after-cut")
    shot_dir = run / "artifacts/video_1/vipe/shot"
    shot_dir.mkdir(parents=True)
    times = np.arange(31, dtype=float) / 10.0
    indices = np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15])
    poses = np.tile(np.eye(4), (len(indices), 1, 1))
    write_prediction(shot_dir / "prediction",
                     iter([(offset, np.full((4, 5), 2.0, dtype=np.float32))
                           for offset in range(len(indices))]),
                     times[indices], indices, poses)
    manifest = shot_dir / "prediction/prediction.json"
    flicker = [{"start_frame": 30, "end_frame": 30,
                "start_pts": times[30], "end_pts": times[30]}]
    row = {"sample_id": "video_1",
           "source": {"sha256": sha, "path": "/input/a.mp4", "kind": "video"},
           "register": {"execution": "succeeded"},
           "quality": {"execution": "succeeded", "readable": True,
                       "status": "needs_review", "frame_count": 31,
                       "pts": times.tolist(), "reasons": [], "hard_boundaries": [],
                       "anomalies": {"flicker": flicker}},
           "analysis": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/analysis",
                        "windows": [
                            {"window_id": "window_1", "start_frame": 0,
                             "end_frame_exclusive": 16, "shot_start": 0},
                            {"window_id": "window_2", "start_frame": 16,
                             "end_frame_exclusive": 31, "shot_start": 16}],
                        "scene_candidates": [{"frame": 30, "pts": times[30],
                                              "reason": "scene_change_candidate",
                                              "detectors": ["adaptive"],
                                              "evidence_images": [
                                                  {"frame": 29,
                                                   "path": "boundary_0000029.jpg"},
                                                  {"frame": 30,
                                                   "path": "boundary_0000030.jpg"}]}]},
           "vipe": {"execution": "failed",
                    "artifact_dir": "artifacts/video_1/vipe/shot",
                    "reason": "pose_homogeneous_or_focal_invalid",
                    "shots": [
                        {"execution": "succeeded",
                         "analysis_window_id": "window_1",
                         "start_frame": 0, "end_frame_exclusive": 16,
                         "prediction_manifest": "prediction/prediction.json",
                         "prediction_manifest_sha256": sha256(manifest)},
                        {"execution": "failed",
                         "analysis_window_id": "window_2",
                         "start_frame": 16, "end_frame_exclusive": 31,
                         "reason": "pose_homogeneous_or_focal_invalid"}]}}
    atomic_json(run / "results.json", [row])
    config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                          "sha256": sha, "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "vipe": {"artifact_mode": "depth_pose"}}
    workflow = SimpleNamespace(run=run, config=config, id="run_1",
                               code_hash="e" * 64)
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(workflow, verification, {})
    assert [clip["source_frame_range"] for clip in snapshot["clips"]] == [[0, 14]]
    assert snapshot["batch"]["export_rules_version"] == "sequence-export"
    entry = snapshot["reports"]["inputs"][0]
    assert entry["status"] == "failed"
    assert entry["reasons"] == ["pose_homogeneous_or_focal_invalid"]
    metrics = entry["metrics"]
    assert metrics["quality_status"] == "passed"
    assert metrics["anomalies"]["flicker"] == []
    assert metrics["raw_anomalies"]["flicker"] == flicker
    assert metrics["quality_refinement"]["excluded_transition_frames"] == [30]
    assert snapshot["reports"]["segment_rejections"] == [
        {"sample_id": "video_1", "analysis_window_id": "window_1",
         "start_frame": 15, "end_frame_exclusive": 16, "reason": "too_short"}]
    boundary_names = [item["filename"] for item in snapshot["reports"]["evidence"]
                      if item["kind"] == "frame"]
    assert boundary_names == ["boundary_0000029.jpg", "boundary_0000030.jpg"]
    previews = [item["source_frame_range"] for item in snapshot["reports"]["evidence"]
                if item.get("kind") == "preview"]
    assert previews == []
    copied = _copy_evidence(tmp_path / "staging",
                            {"evidence": snapshot["reports"]["evidence"]})
    assert len(copied) == 2
    assert snapshot["processing_complete"] is False
    assert snapshot["batch"]["failure_state"] == "partial"


def test_mid_run_stage_failure_still_reports_executed_stages(tmp_path):
    from video2data.shared.storage.local import atomic_json
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    sha = "a" * 64
    row = _stage_row("video_1", sha)
    del row["vipe"]
    run = tmp_path / "runs" / "run_1"
    (run / "stages").mkdir(parents=True)
    atomic_json(run / "stages/analysis.json", {"value": [row], "files": []})
    atomic_json(run / "state.json", {"run_id": "run_1",
                                     "execution": "interrupted",
                                     "failed_stage": "vipe",
                                     "error_code": "vipe_process_failed"})
    from types import SimpleNamespace
    workflow = SimpleNamespace(run=run, config={
        "inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                    "sha256": sha, "kind": "video",
                    "aliases": ["/input/a.mp4"]}],
        "vipe": {"artifact_mode": "depth_pose"}},
        id="run_1", code_hash="e" * 64)
    snapshot = managed_run_snapshot(workflow, None, {})
    entry = snapshot["reports"]["inputs"][0]
    assert entry["status"] == "failed"
    assert entry["stages"]["register"]["execution"] == "succeeded"
    assert entry["stages"]["analysis"]["execution"] == "succeeded"
    assert entry["stages"]["vipe"]["execution"] == "failed"
    assert entry["stages"]["vipe"]["reason"] == "vipe_process_failed"
    assert snapshot["reports"]["stages"]["register"]["execution"] == "succeeded"
    assert snapshot["reports"]["stages"]["vipe"]["execution"] == "failed"
    assert snapshot["processing_complete"] is False


def test_run_state_reads_stage_fallback_without_writing(tmp_path):
    from types import SimpleNamespace

    from video2data.shared.storage.local import atomic_json
    from video2data.core.export.snapshot import managed_run_snapshot
    from video2data.core.pipeline.run_state import load_run_rows, load_run_state

    sha = "a" * 64
    run = tmp_path / "runs" / "run_1"
    stages = run / "stages"
    stages.mkdir(parents=True)
    row = _stage_row("video_1", sha)
    atomic_json(stages / "analysis.json", {"value": [row], "files": []})
    atomic_json(stages / "analysis.state.json", {"execution": "succeeded"})
    atomic_json(run / "state.json", {"execution": "processed"})
    before = {str(path): path.stat().st_mtime_ns
              for path in run.rglob("*") if path.is_file()}
    assert load_run_rows(run) == [row]
    assert load_run_state(run) == {"execution": "processed"}
    assert before == {str(path): path.stat().st_mtime_ns
                      for path in run.rglob("*") if path.is_file()}

    workflow = SimpleNamespace(run=run, id="run_1", code_hash="e" * 64,
                               config={"inputs": [
                                   {"sample_id": "video_1",
                                    "path": "/input/a.mp4", "sha256": sha,
                                    "kind": "video",
                                    "aliases": ["/input/a.mp4"]}],
                                   "vipe": {"artifact_mode": "depth_pose"}})
    snapshot = managed_run_snapshot(workflow, None, {})
    assert snapshot["reports"]["inputs"][0]["status"] == "succeeded"
    assert snapshot["processing_complete"] is False


def test_empty_run_snapshot_keeps_export_exit_contract(tmp_path):
    from video2data.core.pipeline.dataset_bundle import managed_exit_code
    from video2data.core.export.snapshot import managed_run_snapshot

    workflow = _run_dir(tmp_path, rows=[])
    workflow.config = {"inputs": [], "vipe": {}}
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(workflow, verification, {})
    assert snapshot["sequence_available"] is False
    assert snapshot["processing_complete"] is True
    assert managed_exit_code({
        "ok": True, "processing_complete": snapshot["processing_complete"],
        "sequence_available": snapshot["sequence_available"]}) == 1


def test_quality_needs_review_and_anomalies_reach_snapshot(tmp_path):
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    sha = "a" * 64
    quality = {"execution": "succeeded", "readable": True,
               "status": "needs_review", "frame_count": 30,
               "pts": [index / 10.0 for index in range(30)],
               "anomalies": {"blur": [{"start_frame": 0,
                                       "end_frame_exclusive": 3}]},
               "reasons": []}
    workflow = _run_dir(tmp_path, rows=[_stage_row("video_1", sha, quality=quality)])
    workflow.config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                                   "sha256": sha, "kind": "video",
                                   "aliases": ["/input/a.mp4"]}],
                       "vipe": {"artifact_mode": "depth_pose"}}
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(workflow, verification, {})
    entry = snapshot["reports"]["inputs"][0]
    assert entry["status"] == "needs_review"
    assert entry["metrics"]["quality_status"] == "needs_review"
    assert entry["metrics"]["anomalies"]["blur"]
    assert snapshot["processing_complete"] is True


def test_empty_anomaly_categories_are_not_input_reasons(tmp_path):
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    sha = "a" * 64
    anomalies = {"dark": [{"start_frame": 0, "end_frame_exclusive": 3}],
                 "overexposure": []}
    quality = {"execution": "succeeded", "readable": True,
               "status": "needs_review", "frame_count": 30,
               "pts": [index / 10.0 for index in range(30)],
               "anomalies": anomalies, "reasons": []}
    workflow = _run_dir(tmp_path, rows=[_stage_row("video_1", sha, quality=quality)])
    workflow.config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                                   "sha256": sha, "kind": "video",
                                   "aliases": ["/input/a.mp4"]}],
                       "vipe": {"artifact_mode": "depth_pose"}}
    snapshot = managed_run_snapshot(workflow, None, {})
    entry = snapshot["reports"]["inputs"][0]
    assert entry["status"] == "needs_review"
    assert entry["reasons"] == ["quality_needs_review", "dark"]
    assert entry["metrics"]["anomalies"] == anomalies


def test_effective_quality_drives_input_status_and_keeps_raw_metrics(tmp_path):
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    sha = "a" * 64
    pts = [index / 10.0 for index in range(30)]
    flicker = [{"start_frame": 29, "end_frame": 29,
                "start_pts": pts[29], "end_pts": pts[29]}]
    quality = {"execution": "succeeded", "readable": True,
               "status": "needs_review", "frame_count": 30, "pts": pts,
               "anomalies": {"flicker": flicker}, "hard_boundaries": [],
               "reasons": []}
    row = _stage_row("video_1", sha, quality=quality)
    row["analysis"] = {"execution": "succeeded",
                       "artifact_dir": "artifacts/x/analysis", "windows": [],
                       "scene_candidates": [{"frame": 29,
                                             "detectors": ["adaptive"]}]}
    workflow = _run_dir(tmp_path, rows=[row])
    workflow.config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                                   "sha256": sha, "kind": "video",
                                   "aliases": ["/input/a.mp4"]}],
                       "vipe": {"artifact_mode": "depth_pose"}}
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(workflow, verification, {})
    entry = snapshot["reports"]["inputs"][0]
    assert entry["status"] == "succeeded"
    assert entry["reasons"] == []
    assert entry["metrics"]["quality_status"] == "passed"
    assert entry["metrics"]["anomalies"]["flicker"] == []
    assert entry["metrics"]["raw_anomalies"]["flicker"] == flicker
    assert entry["metrics"]["quality_refinement"] == {
        "version": "scene-aware-flicker",
        "excluded_transition_frames": [29]}
    assert row["quality"]["anomalies"]["flicker"] == flicker


def test_boundary_evidence_preserves_both_source_filenames(tmp_path):
    from video2data.shared.storage.local import sha256
    from video2data.core.export.reports.managed_reports import (
        _copy_evidence,
    )
    from video2data.core.export.snapshot import run_evidence

    sha = "a" * 64
    run = tmp_path / "runs" / "run_1"
    analysis_dir = run / "artifacts/video_1/analysis"
    analysis_dir.mkdir(parents=True)
    before = analysis_dir / "boundary_0000029.jpg"
    after = analysis_dir / "boundary_0000030.jpg"
    before.write_bytes(b"before-cut")
    after.write_bytes(b"after-cut")
    row = {"sample_id": "video_1", "source": {"sha256": sha},
           "analysis": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/analysis",
                        "scene_candidates": [{"frame": 30, "evidence_images": [
                            {"path": "boundary_0000029.jpg"},
                            {"path": "boundary_0000030.jpg"}]}]}}
    evidence = run_evidence(run, [row])
    assert [item["filename"] for item in evidence] == [
        "boundary_0000029.jpg", "boundary_0000030.jpg"]
    copied = _copy_evidence(tmp_path / "staging", {"evidence": evidence})
    assert len(copied) == 2
    assert {item["path"] for item in copied} == {
        f"reports/evidence/video_{sha}/analysis_30/boundary_0000029.jpg",
        f"reports/evidence/video_{sha}/analysis_30/boundary_0000030.jpg"}
    assert {item["sha256"] for item in copied} == {sha256(before), sha256(after)}


def test_evidence_reuses_duplicate_reference_and_allows_shared_basename(tmp_path):
    from video2data.shared.storage.local import sha256
    from video2data.core.export.reports.managed_reports import (
        _copy_evidence,
    )
    from video2data.core.export.snapshot import run_evidence

    sha_a, sha_b = "a" * 64, "b" * 64
    run = tmp_path / "runs" / "run_1"
    for name, payload in (("a", b"video-a"), ("b", b"video-b")):
        directory = run / "artifacts" / name / "analysis"
        directory.mkdir(parents=True)
        (directory / "boundary_0000030.jpg").write_bytes(payload)
    rows = [
        {"sample_id": "video_a", "source": {"sha256": sha_a},
         "analysis": {"execution": "succeeded",
                      "artifact_dir": "artifacts/a/analysis",
                      "scene_candidates": [{"frame": 30, "evidence_images": [
                          {"path": "boundary_0000030.jpg"},
                          {"path": "boundary_0000030.jpg"}]}]}},
        {"sample_id": "video_b", "source": {"sha256": sha_b},
         "analysis": {"execution": "succeeded",
                      "artifact_dir": "artifacts/b/analysis",
                      "scene_candidates": [{"frame": 30, "evidence_images": [
                          {"path": "boundary_0000030.jpg"}]}]}},
    ]
    copied = _copy_evidence(tmp_path / "staging",
                            {"evidence": run_evidence(run, rows)})
    assert len(copied) == 2
    by_video = {item["video_id"]: item for item in copied}
    assert by_video[sha_a]["path"] == (
        f"reports/evidence/video_{sha_a}/analysis_30/boundary_0000030.jpg")
    assert by_video[sha_b]["path"] == (
        f"reports/evidence/video_{sha_b}/analysis_30/boundary_0000030.jpg")
    assert by_video[sha_a]["sha256"] == sha256(
        run / "artifacts/a/analysis/boundary_0000030.jpg")
    assert by_video[sha_b]["sha256"] == sha256(
        run / "artifacts/b/analysis/boundary_0000030.jpg")


def test_snapshot_records_weights_manifest_digest(tmp_path):
    from video2data.shared.storage.local import atomic_json, sha256
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    weights = tmp_path / "weights.json"
    atomic_json(weights, {"files": []})
    workflow = _run_dir(tmp_path, rows=[])
    workflow.config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                                   "sha256": "a" * 64, "kind": "video",
                                   "aliases": ["/input/a.mp4"]}],
                       "vipe": {"artifact_mode": "depth_pose",
                                "weights_manifest": str(weights)}}
    snapshot = managed_run_snapshot(workflow, None, {})
    assert snapshot["batch"]["models"]["vipe"]["weights_manifest_sha256"] == sha256(weights)


def test_snapshot_captures_run_lineage(tmp_path):
    from video2data.shared.storage.local import atomic_json
    from video2data.core.export.snapshot import managed_run_snapshot

    workflow = _run_dir(tmp_path, rows=[], state={"execution": "processed"})
    for index, name in enumerate(("register", "quality", "analysis", "vipe")):
        atomic_json(workflow.run / "stages" / (name + ".state.json"), {
            "stage": name, "execution": "succeeded",
            "run_id": f"00000000-0000-0000-0000-00000000000{index}",
            "input_dataset": f"{name}_in", "output_dataset": f"{name}_out"})
    snapshot = managed_run_snapshot(workflow, None, {})
    lineage = snapshot["lineage"]
    assert lineage["run_id"] == "run_1"
    assert [row["stage"] for row in lineage["stages"]] == [
        "register", "quality", "analysis", "vipe"]
    assert all(row["execution"] == "succeeded" for row in lineage["stages"])

    empty = _run_dir(tmp_path / "empty", rows=[],
                     state={"execution": "processed"})
    empty_snapshot = managed_run_snapshot(empty, None, {})
    assert isinstance(empty_snapshot["lineage"], dict)


def test_cli_default_and_pure_export_only_write_sequences(tmp_path, capsys):
    from video2data.shared.storage.local import atomic_json
    from video2data.scripts.entrypoints.export_managed_dataset import main

    run = tmp_path / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {"inputs": []})
    atomic_json(run / "state.json", {"execution": "succeeded"})
    atomic_json(run / "reports/sequence_verification.json",
                _sequence_verification())
    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "results.json", [])
    config = tmp_path / "export.json"
    config.write_text('{"export_color": false}')
    output = tmp_path / "output"

    code = main(["export", "--processing-root", str(tmp_path),
                 "--run-id", RUN_ID, "--output-root", str(output),
                 "--config", str(config)])
    assert code == 1
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed["data_format"] == "sequence"
    bundle = Path(printed["dataset_dir"])
    assert (bundle / "dataset.json").is_file()
    assert not (bundle / "training").exists()
    assert not list(bundle.rglob("samples.npz"))


def test_explicit_phase1_format_is_rejected_before_workflow(
        tmp_path, monkeypatch):
    from video2data.core.pipeline import dataset_bundle as bundle
    from video2data.scripts.entrypoints.export_managed_dataset import export_run
    from video2data.core.export.sequence_bundle import (
        export_sequence_dataset,
    )

    calls = []

    class ForbiddenWorkflow:
        def __init__(self, *args, **kwargs):
            calls.append("workflow")
            raise AssertionError("workflow_constructed")

    def forbidden_preflight(config):
        calls.append("preflight")
        raise AssertionError("preflight_reached")

    monkeypatch.setattr(bundle, "Workflow", ForbiddenWorkflow)
    monkeypatch.setattr(bundle, "validate_managed_preflight", forbidden_preflight)

    runtime = runtime_config()
    runtime["root"] = str(tmp_path / "processing")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="unsupported_data_format"):
        bundle.prepare_managed_dataset(
            runtime, {"data_format": "legacy-format"}, output)
    assert calls == []
    assert not output.exists()

    with pytest.raises(ValueError, match="unsupported_data_format"):
        export_run(tmp_path / "processing", RUN_ID, output,
                   {"data_format": "legacy-format"})
    assert calls == []
    assert not output.exists()

    with pytest.raises(ValueError, match="unsupported_data_format"):
        export_sequence_dataset({}, output, {"data_format": "legacy-format"})
    assert not output.exists()


def test_export_run_rejects_unsafe_or_interrupted_run(tmp_path):
    from video2data.shared.storage.local import atomic_json
    from video2data.scripts.entrypoints.export_managed_dataset import export_run

    run = tmp_path / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {})
    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "state.json", {"execution": "interrupted",
                                     "failed_stage": "vipe"})
    with pytest.raises(ValueError, match="run_not_successful"):
        export_run(tmp_path, RUN_ID, tmp_path / "output", {})
    with pytest.raises(ValueError, match="invalid_run_id"):
        export_run(tmp_path, "../../escape", tmp_path / "output", {})


def _sequence_workflow(tmp_path):
    from video2data.shared.lineage.client import Outbox
    from video2data.core.pipeline.workflow import Workflow

    workflow = object.__new__(Workflow)
    workflow.id = RUN_ID
    workflow.root = tmp_path / "processing"
    workflow.run = workflow.root / "runs" / RUN_ID
    workflow.run.mkdir(parents=True)
    workflow.config = {
        "root": str(workflow.root), "namespace": "test_ns",
        "lineage_endpoint": "http://127.0.0.1:9", "lineage_naming": None,
        "gpu_enabled": False, "parameters": {},
        "vipe": {},
        "inputs": [],
    }
    workflow.code_hash = "e" * 64
    workflow.config_hash = "f" * 64
    workflow.history = []
    workflow.box = Outbox(workflow.run / "outbox",
                          "http://127.0.0.1:9")
    return workflow


def _sequence_verification(passed=True):
    return {
        "cpu_processing_passed": True,
        "blocked_stages": [],
        "failed_stages": [],
        "model_verification": {"passed": passed},
        "errors": [] if passed else ["model_evidence_missing"],
        "passed": passed,
        "processing_complete": passed,
    }


def _verified_sequence_row(run):
    import numpy as np

    from video2data.shared.storage.local import atomic_json

    vipe_root = run / "artifacts/video_1/vipe/window_1"
    (vipe_root / "pose").mkdir(parents=True)
    (vipe_root / "intrinsics").mkdir()
    atomic_json(vipe_root / "invocation.json", {})
    indices = np.arange(10)
    np.savez(vipe_root / "pose/clip.npz", inds=indices,
             data=np.tile(np.eye(4), (10, 1, 1)))
    np.savez(vipe_root / "intrinsics/clip.npz", inds=indices,
             data=np.tile(np.array([100.0, 100.0, 32.0, 24.0]), (10, 1)))
    return {
        "sample_id": "video_1",
        "source": {"sha256": "a" * 64, "path": "/input/a.mp4",
                   "kind": "video"},
        "register": {"execution": "succeeded"},
        "quality": {"execution": "succeeded", "readable": True,
                    "frame_count": 10,
                    "pts": [index / 10.0 for index in range(10)]},
        "analysis": {"execution": "succeeded", "windows": [
            {"window_id": "window_1", "start_frame": 0,
             "end_frame_exclusive": 10}]},
        "vipe": {"execution": "succeeded",
                 "artifact_dir": "artifacts/video_1/vipe",
                 "shots": [{"analysis_window_id": "window_1",
                            "execution": "succeeded", "model_called": True,
                            "backend": "vipe", "output_stem": "clip",
                            "rows": [{"source_frame_index": index}
                                     for index in range(10)]}]},
    }


def test_sequence_verification_accepts_verified_cpu_artifacts(tmp_path):
    from video2data.core.verify.video import (
        sequence_run_verification,
    )

    run = tmp_path / "run"
    run.mkdir()
    result = sequence_run_verification(
        run, [_verified_sequence_row(run)], {})
    assert result["passed"] is True
    assert result["cpu_processing_passed"] is True
    assert result["model_verification"]["passed"] is True


def test_sequence_verification_accepts_core_stages_only(tmp_path):
    from video2data.core.verify.video import (
        sequence_run_verification,
    )

    row = _verified_sequence_row(tmp_path / "run")
    (tmp_path / "run").mkdir(exist_ok=True)

    result = sequence_run_verification(tmp_path / "run", [row], {})

    assert result["passed"] is True
    assert result["model_verification"]["vipe_valid"] == 1
    assert "semantic_verification" not in result


def test_sequence_verification_ignores_removed_stage_keys(tmp_path):
    from video2data.core.verify.video import (
        sequence_run_verification,
    )

    row = _verified_sequence_row(tmp_path / "run")
    row["caption"] = {"execution": "failed", "results": []}
    row["semantic_gate"] = {"execution": "failed", "results": []}
    row["segments"] = {"execution": "failed", "segments": []}
    row["duplicates"] = {"execution": "failed", "pairs": []}

    result = sequence_run_verification(tmp_path / "run", [row], {})

    assert result["passed"] is True
    assert "caption" not in result["failed_stages"]
    assert "segments" not in result["failed_stages"]


def test_sequence_verification_rejects_failed_core_stage(tmp_path):
    from video2data.core.verify.video import (
        sequence_run_verification,
    )

    run = tmp_path / "run"
    run.mkdir()
    row = {
        "sample_id": "video_1",
        "source": {"sha256": "a" * 64, "path": "/input/a.mp4",
                   "kind": "video"},
        "register": {"execution": "succeeded"},
        "quality": {"execution": "succeeded", "readable": True,
                    "frame_count": 10,
                    "pts": [index / 10.0 for index in range(10)]},
        "analysis": {"execution": "succeeded", "windows": [
            {"window_id": "window_1", "start_frame": 0,
             "end_frame_exclusive": 10}]},
        "vipe": {"execution": "failed", "shots": [],
                 "reason": "pose_homogeneous_or_focal_invalid"},
        "caption": {"execution": "failed", "results": []},
        "semantic_gate": {"execution": "blocked", "results": []},
        "segments": {"execution": "succeeded", "segments": []},
    }
    result = sequence_run_verification(run, [row], {})
    assert result["passed"] is False
    assert result["model_verification"]["passed"] is False
    assert "vipe" in result["failed_stages"]
    assert "caption" not in result["failed_stages"]
    assert "semantic_gate" not in result["blocked_stages"]


def test_sequence_workflow_stage_order_is_core_only(tmp_path):
    workflow = _sequence_workflow(tmp_path)
    assert workflow.stage_order == (
        "register", "quality", "analysis", "vipe")


def test_sequence_workflow_does_not_call_removed_stages(
        tmp_path, monkeypatch):
    from video2data.core.pipeline.workflow import Workflow

    workflow = _sequence_workflow(tmp_path)
    calls = []
    monkeypatch.setattr(Workflow, "prepare", lambda self: None)
    monkeypatch.setattr(
        Workflow, "run_operation",
        lambda self, name, rows, node: (
            calls.append(name) or ([], "node_" + name)))
    monkeypatch.setattr(
        Workflow, "freeze_sequence",
        lambda self, rows, duplicate_report: {
            "execution": "processed", "passed": True})

    workflow.execute()

    assert calls == ["register", "quality", "analysis", "vipe"]


def test_sequence_only_workflow_freezes_without_legacy_publication(
        tmp_path, monkeypatch):
    from video2data.shared.storage.local import atomic_json
    from video2data.core.pipeline import workflow as workflow_module

    workflow = _sequence_workflow(tmp_path)
    atomic_json(workflow.run / "environment.json", {"python": "3.12"})
    workflow.history = [{"stage": "vipe",
                         "output_dataset": "vipe_x",
                         "execution": "succeeded"}]
    verification = _sequence_verification()
    monkeypatch.setattr(workflow_module, "sequence_run_verification",
                        lambda *args: verification)

    result = workflow.freeze_sequence([{"sample_id": "video_1"}],
                                      {"groups": []})

    assert result["execution"] == "processed"
    assert result["sequence_verification"] == verification
    assert result["passed"] is True
    assert read_json(workflow.run / "results.json") == [
        {"sample_id": "video_1"}]
    assert read_json(workflow.run / "duplicates.json") == {"groups": []}
    assert read_json(workflow.run / "reports/sequence_verification.json") \
        == verification
    state = read_json(workflow.run / "state.json")
    assert state["execution"] == "processed"
    assert state["sequence_verification"] == verification
    assert not (workflow.root / "published").exists()


def test_sequence_only_workflow_skips_legacy_publication(tmp_path, monkeypatch):
    from video2data.core.pipeline.workflow import Workflow

    workflow = _sequence_workflow(tmp_path)
    calls = []

    monkeypatch.setattr(Workflow, "prepare", lambda self: None)
    monkeypatch.setattr(
        Workflow, "run_operation",
        lambda self, name, rows, node: ([], "node_" + name))
    monkeypatch.setattr(
        Workflow, "freeze_sequence",
        lambda self, rows, duplicate_report=None: (
            calls.append("sequence")
            or dict(_sequence_verification(), execution="processed")))

    result = workflow.execute()
    assert result["execution"] == "processed"
    assert calls == ["sequence"]
    assert not (workflow.root / "published").exists()


def test_web_run_uses_sequence_mode(tmp_path, monkeypatch):
    from video2data.shared.storage.local import atomic_json
    from video2data.core import __main__ as cli

    config_path = tmp_path / "config.json"
    atomic_json(config_path, {"root": str(tmp_path), "inputs": [],
                              "gpu_enabled": False})
    captured = {}

    class FakeWorkflow:
        def __init__(self, config, run_id=None):
            captured["run_id"] = run_id

        def execute(self, stop_after=None):
            return {"execution": "processed"}

    monkeypatch.setattr(cli, "Workflow", FakeWorkflow)
    cli.main(["run", "--config", str(config_path)])
    assert captured == {"run_id": None}


def _manual_sequence_run(tmp_path):
    from video2data.shared.storage.local import atomic_json

    run = tmp_path / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {"inputs": []})
    atomic_json(run / "identity.json", {
        "code_sha256": "e" * 64, "publication_mode": "sequence"})
    atomic_json(run / "state.json", {"execution": "awaiting_manual_step"})
    atomic_json(run / "results.json", [])
    return run


def test_web_verify_uses_sequence_verification(tmp_path, monkeypatch, capsys):
    from video2data.shared.storage.local import atomic_json
    from video2data.core import __main__ as cli
    from video2data.core.verify import video as verifier

    _manual_sequence_run(tmp_path)
    config_path = tmp_path / "config.json"
    atomic_json(config_path, {"root": str(tmp_path), "inputs": [],
                              "gpu_enabled": False})
    monkeypatch.setattr(
        verifier, "sequence_run_verification",
        lambda *a, **k: {"passed": True, "processing_complete": True})
    cli.main(["verify", "--config", str(config_path), "--run-id", RUN_ID])
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_export_run_recomputes_manual_sequence_verification(
        tmp_path, monkeypatch):
    from video2data.scripts.entrypoints import export_managed_dataset as exporter

    _manual_sequence_run(tmp_path)
    monkeypatch.setattr(
        exporter, "_recomputed_sequence_verification",
        lambda run, config: {
            "passed": True, "processing_complete": True,
            "cpu_processing_passed": True, "blocked_stages": [],
            "failed_stages": [], "model_verification": {"passed": True},
            "errors": []})
    result = exporter.export_run(tmp_path, RUN_ID, tmp_path / "output", {})
    assert result["status"] == "created"


def _exportable_sequence_run(tmp_path):
    import numpy as np

    from video2data.shared.storage.local import atomic_json, sha256
    from video2data.core.stages.vipe.vipe_depth_entry import (
        write_prediction,
    )

    run = tmp_path / "runs" / RUN_ID
    row = _verified_sequence_row(run)
    count = 10
    vipe_root = run / "artifacts/video_1/vipe/window_1"
    times = np.arange(count, dtype=float) / 10.0
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.5 * times
    write_prediction(
        vipe_root / "prediction",
        iter([(index, np.full((4, 5), 2.0, dtype=np.float32))
              for index in range(count)]),
        times, np.arange(count), poses,
        intrinsics=np.tile(np.array([[100.0, 0.0, 32.0],
                                     [0.0, 100.0, 24.0],
                                     [0.0, 0.0, 1.0]]),
                           (count, 1, 1)))
    manifest = vipe_root / "prediction/prediction.json"
    shot = row["vipe"]["shots"][0]
    shot.update(prediction_manifest="window_1/prediction/prediction.json",
                prediction_manifest_sha256=sha256(manifest),
                output_stem="clip")
    atomic_json(run / "results.json", [row])
    atomic_json(run / "config.json", {
        "inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                    "sha256": "a" * 64, "kind": "video",
                    "aliases": ["/input/a.mp4"]}],
        "vipe": {"artifact_mode": "depth_pose"}})
    atomic_json(run / "identity.json", {
        "code_sha256": "e" * 64, "publication_mode": "sequence"})
    atomic_json(run / "state.json", {"execution": "awaiting_manual_step"})
    return run


def test_export_run_accepts_completed_manual_sequence_with_artifacts(
        tmp_path):
    from video2data.scripts.entrypoints import export_managed_dataset as exporter

    _exportable_sequence_run(tmp_path)
    result = exporter.export_run(tmp_path, RUN_ID, tmp_path / "output", {})
    assert result["status"] == "created"
    assert result["counts"]["sequences"] == 1


def test_export_run_ignores_verification_failed_on_removed_stages(
        tmp_path):
    from video2data.shared.storage.local import atomic_json
    from video2data.scripts.entrypoints import export_managed_dataset as exporter

    run = _exportable_sequence_run(tmp_path)
    atomic_json(run / "state.json", {"execution": "processed"})
    atomic_json(run / "reports/sequence_verification.json", {
        "passed": False, "errors": ["semantic_screening_missing"],
        "cpu_processing_passed": True, "blocked_stages": [],
        "failed_stages": [], "model_verification": {"passed": True},
        "semantic_verification": {"passed": False}})
    result = exporter.export_run(tmp_path, RUN_ID, tmp_path / "output", {})
    assert result["status"] == "created"


def test_sequence_mode_never_uses_legacy_resume(tmp_path, monkeypatch):
    from video2data.shared.storage.local import atomic_json
    from video2data.core.pipeline.workflow import Workflow

    workflow = _sequence_workflow(tmp_path)
    atomic_json(workflow.run / "publication.json",
                {"dataset_version": "review_x"})
    calls = []

    monkeypatch.setattr(Workflow, "prepare", lambda self: None)
    monkeypatch.setattr(
        Workflow, "run_operation",
        lambda self, name, rows, node: ([], "node_" + name))
    monkeypatch.setattr(
        Workflow, "freeze_sequence",
        lambda self, rows, duplicate_report: (
            calls.append("sequence") or _sequence_verification()))
    workflow.execute()
    assert calls == ["sequence"]


def test_publication_mode_cannot_change_on_resume(tmp_path):
    from video2data.shared.storage.local import atomic_json, digest

    workflow = _sequence_workflow(tmp_path)
    workflow.config_hash = digest(workflow.config)
    atomic_json(workflow.run / "config.json", workflow.config)
    atomic_json(workflow.run / "identity.json", {
        "run_id": RUN_ID, "code_sha256": workflow.code_hash,
        "config_sha256": workflow.config_hash,
        "publication_mode": "legacy"})

    with pytest.raises(ValueError,
                       match="changed_publication_mode_requires_new_run"):
        workflow.prepare()


def test_failed_sequence_verification_marks_processing_incomplete(tmp_path):
    from video2data.core.pipeline.dataset_bundle import managed_exit_code
    from video2data.core.export.snapshot import managed_run_snapshot

    sha = "a" * 64
    workflow = _run_dir(tmp_path, rows=[_stage_row("video_1", sha)])
    workflow.config = {
        "inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                    "sha256": sha, "kind": "video",
                    "aliases": ["/input/a.mp4"]}],
        "vipe": {"artifact_mode": "depth_pose"}}
    verification = dict(
        _sequence_verification(), passed=False,
        errors=["model_evidence_missing"])
    snapshot = managed_run_snapshot(workflow, verification, {})
    assert snapshot["processing_complete"] is False
    assert snapshot["batch"]["failure_state"] == "partial"
    assert managed_exit_code({
        "ok": True, "processing_complete": snapshot["processing_complete"],
        "sequence_available": snapshot["sequence_available"]}) == 1


def test_legacy_qwen_run_is_rejected_on_export(tmp_path):
    from video2data.shared.storage.local import atomic_json
    from video2data.core.export.snapshot import (
        managed_run_snapshot,
    )

    workflow = _sequence_workflow(tmp_path)
    atomic_json(workflow.run / "results.json",
                [{"qwen": {"execution": "succeeded"}}])
    with pytest.raises(ValueError, match="legacy_stage_key_removed"):
        managed_run_snapshot(workflow, {}, {})


def test_sequence_finalize_restores_state_after_processed_rewrite(
        tmp_path, monkeypatch):
    from video2data.shared.storage.local import atomic_json

    workflow = _sequence_workflow(tmp_path)
    workflow.history = [{"stage": "vipe",
                         "output_dataset": "vipe_x",
                         "execution": "succeeded"}]
    atomic_json(workflow.run / "reports/sequence_verification.json",
                _sequence_verification())
    monkeypatch.setattr(
        "video2data.core.pipeline.workflow."
        "verify_sequence_dataset",
        lambda path: {"passed": True, "errors": []})
    result = _fake_sequence_export(tmp_path)
    workflow.emit(workflow.state("workflow", workflow.id, "input_node",
                                 parent=False), "START")

    workflow.finalize_sequence(result)
    atomic_json(workflow.run / "state.json",
                {"run_id": workflow.id, "execution": "processed"})
    workflow.history = read_json(workflow.run / "stage_history.json")
    restored = workflow.finalize_sequence(result)

    assert restored["execution"] == "succeeded"
    state = read_json(workflow.run / "state.json")
    assert state["execution"] == "succeeded"
    assert state["dataset_id"] == result["dataset_id"]
    assert state["manifest_sha256"] == result["manifest_sha256"]


def test_sequence_export_identity_conflict(tmp_path, monkeypatch):
    from video2data.shared.storage.local import atomic_json, sha256

    workflow = _sequence_workflow(tmp_path)
    workflow.history = [{"stage": "vipe",
                         "output_dataset": "vipe_x",
                         "execution": "succeeded"}]
    atomic_json(workflow.run / "reports/sequence_verification.json",
                _sequence_verification())
    monkeypatch.setattr(
        "video2data.core.pipeline.workflow."
        "verify_sequence_dataset",
        lambda path: {"passed": True, "errors": []})
    first = _fake_sequence_export(tmp_path)
    workflow.emit(workflow.state("workflow", workflow.id, "input_node",
                                 parent=False), "START")
    workflow.finalize_sequence(first)

    second_bundle = tmp_path / "output" / "dataset_other"
    second_bundle.mkdir(parents=True)
    atomic_json(second_bundle / "manifest.json", {
        "dataset_id": "dataset_other",
        "processing_complete": True, "sequence_available": True})
    second = dict(first, dataset_id="dataset_other",
                  dataset_dir=str(second_bundle),
                  manifest_uri=(second_bundle / "manifest.json").as_uri(),
                  manifest_sha256=sha256(second_bundle / "manifest.json"))
    with pytest.raises(ValueError,
                       match="sequence_export_identity_conflict"):
        workflow.finalize_sequence(second)


def test_prepare_managed_dataset_finalizes_only_on_success(
        tmp_path, monkeypatch):
    from video2data.core.pipeline import dataset_bundle

    runtime = {
        "root": str(tmp_path / "processing"),
        "parameters": {"segmentation_strategy": "scene"},
        "vipe": {"artifact_mode": "depth_pose", "python": "/bin/true",
                 "inference_long_edge": 512, "min_free_memory_mb": 0},
        "gpu_enabled": True,
        "namespace": "test_ns", "inputs": [], "lineage_naming": None,
        "lineage_endpoint": "http://127.0.0.1:9",
    }
    calls = []
    state = {"fail": False}

    class FakeWorkflow:
        def __init__(self, config, run_id=None):
            self.config = config
            self.id = "run_fake"
            self.run = tmp_path / "processing" / "runs" / "run_fake"
            self.finalized = []
            calls.append("workflow")

        def execute(self):
            if state["fail"]:
                raise RuntimeError("boom")
            return _sequence_verification()

        def finalize_sequence(self, result):
            self.finalized.append(result)
            return {"execution": "succeeded"}

    monkeypatch.setattr(dataset_bundle, "Workflow", FakeWorkflow)
    monkeypatch.setattr(dataset_bundle, "managed_run_snapshot",
                        lambda workflow, verification, policy: {})
    monkeypatch.setattr(dataset_bundle, "export_sequence_dataset",
                        lambda snapshot, output, policy: {
                            "ok": True, "dataset_id": "dataset_x",
                            "dataset_dir": str(tmp_path / "output"),
                            "processing_complete": True,
                            "sequence_available": True})

    result = dataset_bundle.prepare_managed_dataset(
        runtime, {}, tmp_path / "output")
    assert result["execution"] == "succeeded"
    assert calls == ["workflow"]

    state["fail"] = True
    failed = dataset_bundle.prepare_managed_dataset(
        runtime, {}, tmp_path / "output", run_id=RUN_ID)
    assert "execution" not in failed
    assert failed["processing_error"] == "RuntimeError"
    assert calls[-1] == "workflow"


def _fake_sequence_export(tmp_path):
    from video2data.shared.storage.local import atomic_json, sha256

    bundle = tmp_path / "output" / "dataset_abc"
    bundle.mkdir(parents=True)
    atomic_json(bundle / "manifest.json", {
        "schema_version": "zero-foundry/sequence-dataset",
        "dataset_id": "dataset_abc",
        "processing_complete": True,
        "sequence_available": True,
    })
    return {
        "ok": True, "dataset_id": "dataset_abc",
        "dataset_dir": str(bundle),
        "manifest_uri": (bundle / "manifest.json").as_uri(),
        "manifest_sha256": sha256(bundle / "manifest.json"),
        "processing_complete": True, "sequence_available": True,
        "counts": {"inputs": 1, "videos": 1, "sequences": 1, "frames": 3},
        "errors": [],
    }


def _outbox_events(run):
    from video2data.shared.storage.local import read_json
    return [read_json(path) for folder in ("pending", "sent")
            for path in (run / "outbox" / folder).glob("*.json")]


def test_sequence_finalize_is_idempotent(tmp_path, monkeypatch):
    from video2data.shared.storage.local import atomic_json
    from video2data.core.pipeline import workflow as workflow_module

    workflow = _sequence_workflow(tmp_path)
    workflow.history = [{"stage": "vipe",
                         "output_dataset": "vipe_x",
                         "execution": "succeeded"}]
    atomic_json(workflow.run / "reports/sequence_verification.json",
                _sequence_verification())
    monkeypatch.setattr(workflow_module, "verify_sequence_dataset",
                        lambda path: {"passed": True, "errors": []})
    result = _fake_sequence_export(tmp_path)
    workflow.emit(workflow.state("workflow", workflow.id, "input_node",
                                 parent=False), "START")

    first = workflow.finalize_sequence(result)
    assert first["execution"] == "succeeded"
    receipt_path = workflow.run / "sequence_exports" / "dataset_abc.json"
    receipt = read_json(receipt_path)
    events = _outbox_events(workflow.run)
    history = read_json(workflow.run / "stage_history.json")

    second = workflow.finalize_sequence(result)
    assert second["execution"] == "succeeded"
    assert read_json(receipt_path)["export_run_id"] == receipt["export_run_id"]
    assert _outbox_events(workflow.run) == events
    assert read_json(workflow.run / "stage_history.json") == history
    assert [event["eventType"] for event in events].count("COMPLETE") == 2


def test_sequence_finalize_recovers_after_interruption(tmp_path, monkeypatch):
    from video2data.shared.storage.local import atomic_json

    workflow = _sequence_workflow(tmp_path)
    workflow.history = [{"stage": "vipe",
                         "output_dataset": "vipe_x",
                         "execution": "succeeded"}]
    atomic_json(workflow.run / "reports/sequence_verification.json",
                _sequence_verification())
    monkeypatch.setattr(
        "video2data.core.pipeline.workflow."
        "verify_sequence_dataset",
        lambda path: {"passed": True, "errors": []})
    result = _fake_sequence_export(tmp_path)
    workflow.emit(workflow.state("workflow", workflow.id, "input_node",
                                 parent=False), "START")

    workflow.finalize_sequence(result)
    receipt_path = workflow.run / "sequence_exports" / "dataset_abc.json"
    receipt = read_json(receipt_path)
    events = _outbox_events(workflow.run)
    history = read_json(workflow.run / "stage_history.json")

    atomic_json(receipt_path, dict(receipt, execution="pending_finalize"))
    (workflow.run / "state.json").unlink()
    workflow.history = read_json(workflow.run / "stage_history.json")
    recovered = workflow.finalize_sequence(result)

    assert recovered["execution"] == "succeeded"
    assert read_json(receipt_path)["export_run_id"] == receipt["export_run_id"]
    assert _outbox_events(workflow.run) == events
    assert read_json(workflow.run / "stage_history.json") == history
    assert read_json(workflow.run / "state.json")["execution"] == "succeeded"


def _prediction_run(tmp_path):
    import numpy as np

    from video2data.shared.storage.local import atomic_json, sha256
    from video2data.core.stages.vipe.vipe_depth_entry import (
        write_prediction,
    )

    sha = "a" * 64
    run = tmp_path / "runs" / RUN_ID
    shot_dir = run / "artifacts/video_1/vipe/shot"
    shot_dir.mkdir(parents=True)
    count = 8
    times = np.arange(count, dtype=float) / 10.0
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = 0.5 * times
    write_prediction(shot_dir / "prediction",
                     iter([(index, np.full((4, 5), 2.0, dtype=np.float32))
                           for index in range(count)]),
                     times, np.arange(count), poses)
    prediction_manifest = shot_dir / "prediction/prediction.json"
    row = {"sample_id": "video_1",
           "source": {"sha256": sha, "path": "/input/a.mp4",
                      "kind": "video"},
           "register": {"execution": "succeeded"},
           "quality": {"execution": "succeeded", "readable": True,
                       "frame_count": count, "pts": times.tolist()},
           "analysis": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/analysis",
                        "windows": [{"window_id": "window_1",
                                     "start_frame": 0,
                                     "end_frame_exclusive": count,
                                     "shot_start": 0}]},
           "vipe": {"execution": "succeeded",
                    "artifact_dir": "artifacts/video_1/vipe/shot",
                    "shots": [{"execution": "succeeded",
                               "analysis_window_id": "window_1",
                               "start_frame": 0,
                               "end_frame_exclusive": count,
                               "prediction_manifest":
                                   "prediction/prediction.json",
                               "prediction_manifest_sha256":
                                   sha256(prediction_manifest)}]}}
    config = {"inputs": [{"sample_id": "video_1",
                          "path": "/input/a.mp4", "sha256": sha,
                          "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "parameters": {"segmentation_strategy": "hybrid"},
              "vipe": {"artifact_mode": "depth_pose", "commit": "abc"},
              "gpu_enabled": True}
    atomic_json(run / "results.json", [row])
    atomic_json(run / "config.json", config)
    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "state.json", {"execution": "processed"})
    atomic_json(run / "reports/sequence_verification.json",
                _sequence_verification())
    return run


def test_export_run_accepts_sequence_only_run(tmp_path):
    from video2data.scripts.entrypoints.export_managed_dataset import export_run
    from video2data.core.verify.sequence_bundle import (
        verify_sequence_dataset,
    )

    run = _prediction_run(tmp_path)
    result = export_run(tmp_path, RUN_ID, tmp_path / "output",
                        {"export_color": False, "max_gap_factor": 1.5})
    assert result["status"] == "created"
    assert result["counts"]["sequences"] == 1
    assert verify_sequence_dataset(
        Path(result["dataset_dir"]))["passed"] is True
    assert not (run / "publication.json").exists()
    assert not (tmp_path / "published").exists()


def test_export_run_rejects_failed_sequence_verification(
        tmp_path):
    from video2data.shared.storage.local import atomic_json
    from video2data.scripts.entrypoints.export_managed_dataset import export_run

    run = tmp_path / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {"inputs": []})
    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "state.json", {"execution": "processed"})
    atomic_json(run / "reports/verification.json",
                {"cpu_processing_passed": True, "blocked_stages": [],
                 "model_verification": {"passed": True}})
    atomic_json(run / "reports/sequence_verification.json",
                _sequence_verification(passed=False))
    with pytest.raises(ValueError, match="run_not_verified"):
        export_run(tmp_path, RUN_ID, tmp_path / "output", {})


@pytest.mark.parametrize("state", [
    {"execution": "interrupted"},
    {"execution": "interrupted_for_test"},
    {"execution": "failed_stage"},
    {"execution": "unknown"},
    {"execution": "succeeded", "failed_stage": "vipe"},
])
def test_export_run_rejects_non_success_states(tmp_path, state):
    from video2data.shared.storage.local import atomic_json
    from video2data.scripts.entrypoints.export_managed_dataset import export_run

    run = tmp_path / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {"inputs": []})
    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "state.json", state)
    atomic_json(run / "reports/sequence_verification.json",
                _sequence_verification())
    with pytest.raises(ValueError, match="run_not_successful"):
        export_run(tmp_path, RUN_ID, tmp_path / "output", {})


def test_export_run_accepts_legacy_run_without_publication(tmp_path):
    from video2data.shared.storage.local import atomic_json
    from video2data.scripts.entrypoints.export_managed_dataset import export_run

    run = tmp_path / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {"inputs": []})
    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "state.json", {})
    atomic_json(run / "results.json", [])
    atomic_json(run / "reports/sequence_verification.json",
                _sequence_verification())
    result = export_run(tmp_path, RUN_ID, tmp_path / "output", {})
    assert result["status"] == "created"
    assert Path(result["dataset_dir"]).is_dir()
    assert not (tmp_path / "published").exists()


def test_run_config_and_pure_export_share_dataset_identity(tmp_path):
    from video2data.shared.storage.local import atomic_json
    from video2data.shared.configs.run_config import export_config, load_run_config
    from video2data.scripts.entrypoints.export_managed_dataset import export_run

    run = tmp_path / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {"inputs": []})
    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "state.json", {"execution": "processed"})
    atomic_json(run / "results.json", [])
    atomic_json(run / "reports/sequence_verification.json",
                _sequence_verification())
    work = tmp_path / "work"
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        "profile: zero-foundry\n"
        "common:\n"
        f"  run: {{work_root: {work}, output_root: {tmp_path / 'out'}, "
        "namespace: test, gpu_enabled: true}\n"
        f"register: {{input_dir: {tmp_path / 'input'}}}\n"
        "quality: {}\n"
        "analysis: {strategy: scene, detector: content}\n"
        "vipe: {artifact_mode: depth_pose}\n"
        "export: {export_color: false, max_gap_factor: 1.5}\n",
        encoding="utf-8")
    policy = export_config(load_run_config(config_path))
    output = tmp_path / "output"
    first = export_run(tmp_path, RUN_ID, output, policy)
    direct = export_run(tmp_path, RUN_ID, output,
                        {"export_color": False, "max_gap_factor": 1.5})
    assert direct["dataset_id"] == first["dataset_id"]
    assert direct["status"] == "reused"

    changed = export_run(tmp_path, RUN_ID, output,
                         {"export_color": True, "max_gap_factor": 1.5})
    assert changed["dataset_id"] != first["dataset_id"]
    assert changed["status"] == "created"


def test_export_cli_uses_configured_output_root(tmp_path, monkeypatch):
    from video2data.scripts.entrypoints import export_managed_dataset as cli

    output = tmp_path / "out"
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        "profile: zero-foundry\n"
        "common:\n"
        f"  run: {{work_root: {tmp_path / 'work'}, output_root: {output}, "
        "namespace: test, gpu_enabled: true}\n"
        f"register: {{input_dir: {tmp_path / 'input'}}}\n"
        "quality: {}\n"
        "analysis: {}\n"
        "vipe: {artifact_mode: depth_pose}\n"
        "export: {}\n",
        encoding="utf-8")
    captured = {}

    def fake_export(processing_root, run_id, output_root, policy):
        captured["output_root"] = output_root
        return {"ok": True, "processing_complete": True,
                "sequence_available": True, "counts": {"samples": 1}}

    monkeypatch.setattr(cli, "export_run", fake_export)
    assert cli.main(["export", "--processing-root", str(tmp_path),
                     "--run-id", RUN_ID,
                     "--run-config", str(config_path)]) == 0
    assert captured["output_root"] == output


def test_code_snapshot_paths_are_package_relative():
    from video2data.core.pipeline.workflow import snapshot
    records, payload = snapshot()
    assert records and payload
    assert all(record["path"].startswith("video2data/") for record in records)
    assert any(record["path"] == "video2data/core/pipeline/workflow.py" for record in records)
