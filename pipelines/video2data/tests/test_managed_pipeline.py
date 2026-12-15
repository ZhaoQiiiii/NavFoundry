"""Managed profile CLI/preflight: legacy path unchanged, no old WAM/VLA derivation."""
import json
from pathlib import Path

import pytest

from video2data.common.storage.local import read_json
from video2data.workflows.web_video_to_dataset.dataset_bundle import (
    managed_exit_code,
    validate_managed_preflight,
)

RUN_ID = "11111111-1111-1111-1111-111111111111"


def runtime_config():
    return {
        "parameters": {"segmentation_strategy": "hybrid"},
        "trajectory": {"backend": "vipe"},
        "vipe": {"artifact_mode": "depth_pose", "executable": "vipe",
                 "python": "/opt/vipe/bin/python"},
        "gpu_enabled": True,
    }


def test_fixed_strategy_or_unsupported_backend_fails_preflight():
    assert validate_managed_preflight(runtime_config()) is True
    fixed = runtime_config()
    fixed["parameters"]["segmentation_strategy"] = "fixed"
    with pytest.raises(ValueError, match="managed_profile_requires_scene_strategy"):
        validate_managed_preflight(fixed)
    pi3 = runtime_config()
    pi3["trajectory"]["backend"] = "pi3"
    with pytest.raises(ValueError, match="managed_profile_requires_vipe_backend"):
        validate_managed_preflight(pi3)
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
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
    assert managed_exit_code({"ok": True, "data_format": "phase1-v1",
                              "processing_complete": True,
                              "counts": {"samples": 1}}) == 1


def test_old_profile_and_cli_are_unchanged(tmp_path, monkeypatch, capsys):
    from video2data.scripts.pipeline import run_video_dataset as cli

    runtime = tmp_path / "runtime.json"
    derivation = tmp_path / "derivation.json"
    runtime.write_text("{}")
    derivation.write_text("{}")
    output = tmp_path / "candidates"
    calls = []

    def legacy(config, derivation_config, output_root):
        calls.append((config, derivation_config, output_root))
        return {"ok": True, "run_id": "run_1"}

    monkeypatch.setattr(cli, "prepare_video_dataset_bundle", legacy)
    monkeypatch.setattr(cli, "prepare_managed_dataset",
                        lambda *args, **kwargs: pytest.fail("managed path used"))
    code = cli.main(["--runtime-config", str(runtime), "--derivation-config",
                     str(derivation), "--output-root", str(output)])
    assert code == 0
    assert len(calls) == 1
    assert json.loads(capsys.readouterr().out.strip())["ok"] is True


def test_new_profile_does_not_run_old_wam_vla_derivation(tmp_path, monkeypatch, capsys):
    from video2data.scripts.pipeline import run_video_dataset as cli

    runtime = tmp_path / "runtime.json"
    export_config = tmp_path / "export.json"
    runtime.write_text("{}")
    export_config.write_text('{"export_color": false}')
    output = tmp_path / "output"
    managed_calls = []

    monkeypatch.setattr(cli, "build_managed_runtime_config",
                        lambda template, args: {"parameters": {},
                                                "trajectory": {"backend": "vipe"},
                                                "vipe": {"artifact_mode": "depth_pose"},
                                                "gpu_enabled": True})
    monkeypatch.setattr(cli, "prepare_video_dataset_bundle",
                        lambda *args: pytest.fail("legacy derivation used"))

    def managed(config, policy, output_root, resources, run_id=None):
        managed_calls.append((config, policy, output_root))
        return {"ok": True, "processing_complete": True,
                "sequence_available": True, "counts": {"samples": 1},
                "dataset_dir": str(output)}

    monkeypatch.setattr(cli, "prepare_managed_dataset", managed)
    code = cli.main(["--runtime-config", str(runtime),
                     "--output-profile", "zero-foundry",
                     "--export-config", str(export_config),
                     "--work-root", str(tmp_path / "processing"),
                     "--video", "/input/a.mp4", "--output-root", str(output)])
    assert code == 0
    assert len(managed_calls) == 1
    assert managed_calls[0][1]["export_color"] is False
    assert json.loads(capsys.readouterr().out.strip())["dataset_dir"] == str(output)


def test_managed_cli_passes_sequence_data_format(tmp_path, monkeypatch, capsys):
    from video2data.scripts.pipeline import run_video_dataset as cli

    runtime = tmp_path / "runtime.json"
    export_config = tmp_path / "export.json"
    runtime.write_text("{}")
    export_config.write_text('{"data_format": "sequence-v1"}')
    output = tmp_path / "output"
    captured = {}

    monkeypatch.setattr(cli, "build_managed_runtime_config",
                        lambda template, args: {"parameters": {},
                                                "trajectory": {"backend": "vipe"},
                                                "vipe": {"artifact_mode": "depth_pose"},
                                                "gpu_enabled": True})

    def managed(config, policy, output_root, resources, run_id=None):
        captured["policy"] = policy
        return {"ok": True, "data_format": "sequence-v1",
                "processing_complete": True, "sequence_available": True,
                "counts": {"inputs": 1, "videos": 1,
                           "sequences": 1, "frames": 3}}

    monkeypatch.setattr(cli, "prepare_managed_dataset", managed)
    code = cli.main(["--runtime-config", str(runtime),
                     "--output-profile", "zero-foundry",
                     "--export-config", str(export_config),
                     "--work-root", str(tmp_path / "processing"),
                     "--video", "/input/a.mp4", "--output-root", str(output)])
    assert code == 0
    assert captured["policy"]["data_format"] == "sequence-v1"
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed["data_format"] == "sequence-v1"
    assert printed["sequence_available"] is True


def test_export_cli_prints_sequence_data_format(tmp_path, monkeypatch, capsys):
    from video2data.scripts.pipeline import export_managed_dataset as cli

    config = tmp_path / "export.json"
    config.write_text('{"data_format": "sequence-v1"}')
    captured = {}

    def fake_export(processing_root, run_id, output_root, policy):
        captured["policy"] = policy
        return {"ok": True, "data_format": "sequence-v1",
                "processing_complete": True, "sequence_available": False,
                "counts": {"inputs": 1, "videos": 1,
                           "sequences": 0, "frames": 0}}

    monkeypatch.setattr(cli, "export_run", fake_export)
    code = cli.main(["export", "--processing-root", str(tmp_path),
                     "--run-id", RUN_ID, "--output-root", str(tmp_path / "out"),
                     "--config", str(config)])
    assert code == 1
    assert captured["policy"]["data_format"] == "sequence-v1"
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed["data_format"] == "sequence-v1"
    assert printed["sequence_available"] is False


def test_managed_cli_rejects_conflicting_inputs(tmp_path, monkeypatch, capsys):
    from video2data.scripts.pipeline import run_video_dataset as cli

    runtime = tmp_path / "runtime.json"
    export_config = tmp_path / "export.json"
    runtime.write_text("{}")
    export_config.write_text("{}")
    monkeypatch.setattr(cli, "build_managed_runtime_config",
                        lambda template, args: pytest.fail("must not build config"))
    code = cli.main(["--runtime-config", str(runtime),
                     "--output-profile", "zerofoundry-managed-dataset-v1",
                     "--export-config", str(export_config),
                     "--work-root", str(tmp_path / "processing"),
                     "--video", "/input/a.mp4", "--input-dir", str(tmp_path),
                     "--output-root", str(tmp_path / "output")])
    assert code == 2
    assert json.loads(capsys.readouterr().out.strip())[
        "error"] == "video_and_input_dir_are_mutually_exclusive"


def test_collect_video_inputs_dedupes_by_content_and_enforces_batch_limit(tmp_path):
    import shutil

    import cv2
    import numpy as np

    from video2data.tasks.acquisition.web_video_ingest.video_input import (
        collect_video_inputs,
        input_videos,
    )

    template_path = (Path(__file__).resolve().parents[3]
                     / "pipelines/video2data/configs/base.yaml")
    from video2data.configs.sections import load_video_template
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

    from video2data.common.storage.local import atomic_json, sha256
    from video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
        write_prediction,
    )
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
                               "prediction_manifest_sha256": sha256(prediction_manifest)}]},
           "qwen": {"execution": "succeeded"},
           "semantic_gate": {"execution": "succeeded"},
           "segments": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/segments", "segments": []}}
    atomic_json(run / "results.json", [row])
    config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                          "sha256": sha, "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "parameters": {"segmentation_strategy": "hybrid"},
              "trajectory": {"backend": "vipe"},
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
    assert snapshot["batch"]["export_rules_version"] == "sequence-export-v1"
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
        {"export_color": False, "data_format": "sequence-v1"})
    assert sequence_snapshot["batch"]["export_rules_version"] == "sequence-export-v1"
    assert sequence_snapshot["clips"][0]["image_geometry"] == receipt

    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "config.json", config)
    atomic_json(run / "state.json", {"run_id": RUN_ID, "execution": "succeeded"})
    atomic_json(run / "reports/verification.json",
                {"cpu_processing_passed": True, "blocked_stages": [],
                 "model_verification": {"passed": True}})
    atomic_json(run / "publication.json", {"dataset_version": "review_fixture"})
    from video2data.scripts.pipeline.export_managed_dataset import export_run
    result = export_run(tmp_path, RUN_ID, tmp_path / "output",
                        {"export_color": False, "max_gap_factor": 1.5})
    assert result["status"] == "created"
    assert result["data_format"] == "sequence-v1"
    assert result["counts"]["sequences"] == 1
    index = read_json(Path(result["dataset_dir"]) / "dataset.json")
    assert index["counts"]["sequences"] == 1
    assert not (Path(result["dataset_dir"]) / "training").exists()
    from video2data.tasks.evaluation.manifest_validate.sequence_bundle import (
        verify_sequence_dataset,
    )
    assert verify_sequence_dataset(Path(result["dataset_dir"]))["passed"] is True


def _run_dir(tmp_path, rows=None, state=None):
    from types import SimpleNamespace

    from video2data.common.storage.local import atomic_json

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
                    "artifact_dir": "artifacts/x/vipe", "shots": []},
           "qwen": {"execution": "succeeded"},
           "semantic_gate": {"execution": "succeeded"},
           "segments": {"execution": "succeeded",
                        "artifact_dir": "artifacts/x/segments", "segments": []}}
    if vipe_execution != "succeeded":
        row["vipe"]["reason"] = "vipe_process_failed"
    return row


def test_partial_vipe_failure_marks_processing_incomplete(tmp_path):
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
        managed_exit_code,
        managed_run_snapshot,
    )

    sha_a, sha_b = "a" * 64, "b" * 64
    workflow = _run_dir(tmp_path, rows=[
        _stage_row("video_1", sha_a, "succeeded"),
        _stage_row("video_2", sha_b, "failed")])
    workflow.config = {"inputs": [
        {"sample_id": "video_1", "path": "/input/a.mp4", "sha256": sha_a,
         "kind": "video", "aliases": ["/input/a.mp4"]},
        {"sample_id": "video_2", "path": "/input/b.mp4", "sha256": sha_b,
         "kind": "video", "aliases": ["/input/b.mp4"]}],
        "trajectory": {"backend": "vipe"},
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

    from video2data.common.storage.local import atomic_json, sha256
    from video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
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
                    "shots": [shot_1, shot_2]},
           "qwen": {"execution": "succeeded"},
           "semantic_gate": {"execution": "succeeded"},
           "segments": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/segments",
                        "segments": []}}
    atomic_json(run / "results.json", [row])
    config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                          "sha256": sha, "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "parameters": {"segmentation_strategy": "hybrid"},
              "trajectory": {"backend": "vipe"},
              "vipe": {"artifact_mode": "depth_pose", "commit": "abc"},
              "gpu_enabled": True}
    workflow = SimpleNamespace(run=run, config=config, id="run_1",
                               code_hash="e" * 64)
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    return workflow, verification


def test_failed_vipe_sample_keeps_verified_successful_windows(tmp_path):
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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

    from video2data.common.storage.local import atomic_json, sha256
    from video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
        write_prediction,
    )
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
    segments_dir = run / "artifacts/video_1/segments"
    segments_dir.mkdir(parents=True)
    (segments_dir / "preview_0_4.mp4").write_bytes(b"four-frame-preview")
    (segments_dir / "preview_5_6.mp4").write_bytes(b"one-frame-preview")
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
                               "prediction_manifest_sha256": sha256(manifest)}]},
           "qwen": {"execution": "succeeded"},
           "semantic_gate": {"execution": "succeeded"},
           "segments": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/segments",
                        "segments": [
                            {"analysis_window_id": "window_1", "start_frame": 0,
                             "end_frame_exclusive": 4, "media": "preview_0_4.mp4"},
                            {"analysis_window_id": "window_1", "start_frame": 5,
                             "end_frame_exclusive": 6, "media": "preview_5_6.mp4"}]}}
    atomic_json(run / "results.json", [row])
    config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                          "sha256": sha, "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "trajectory": {"backend": "vipe"},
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
    assert previews == [[0, 4]]


def test_combined_cleaning_regressions_export_one_verified_window(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from video2data.common.storage.local import atomic_json, sha256
    from video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
        write_prediction,
    )
    from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
        _copy_evidence,
    )
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
    segments_dir = run / "artifacts/video_1/segments"
    segments_dir.mkdir(parents=True)
    (segments_dir / "preview_0_14.mp4").write_bytes(b"normal-preview")
    (segments_dir / "preview_15_16.mp4").write_bytes(b"one-frame-preview")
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
                         "reason": "pose_homogeneous_or_focal_invalid"}]},
           "qwen": {"execution": "succeeded"},
           "semantic_gate": {"execution": "succeeded"},
           "segments": {"execution": "succeeded",
                        "artifact_dir": "artifacts/video_1/segments",
                        "segments": [
                            {"analysis_window_id": "window_1", "start_frame": 0,
                             "end_frame_exclusive": 14,
                             "media": "preview_0_14.mp4"},
                            {"analysis_window_id": "window_1", "start_frame": 15,
                             "end_frame_exclusive": 16,
                             "media": "preview_15_16.mp4"}]}}
    atomic_json(run / "results.json", [row])
    config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                          "sha256": sha, "kind": "video",
                          "aliases": ["/input/a.mp4"]}],
              "trajectory": {"backend": "vipe"},
              "vipe": {"artifact_mode": "depth_pose"}}
    workflow = SimpleNamespace(run=run, config=config, id="run_1",
                               code_hash="e" * 64)
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(workflow, verification, {})
    assert [clip["source_frame_range"] for clip in snapshot["clips"]] == [[0, 14]]
    assert snapshot["batch"]["export_rules_version"] == "sequence-export-v1"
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
    assert previews == [[0, 14]]
    copied = _copy_evidence(tmp_path / "staging",
                            {"evidence": snapshot["reports"]["evidence"]})
    assert len(copied) == 3
    assert snapshot["processing_complete"] is False
    assert snapshot["batch"]["failure_state"] == "partial"


def test_mid_run_stage_failure_still_reports_executed_stages(tmp_path):
    from video2data.common.storage.local import atomic_json
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
        "trajectory": {"backend": "vipe"},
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


def test_quality_needs_review_and_anomalies_reach_snapshot(tmp_path):
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
                       "trajectory": {"backend": "vipe"},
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
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
                       "trajectory": {"backend": "vipe"},
                       "vipe": {"artifact_mode": "depth_pose"}}
    snapshot = managed_run_snapshot(workflow, None, {})
    entry = snapshot["reports"]["inputs"][0]
    assert entry["status"] == "needs_review"
    assert entry["reasons"] == ["quality_needs_review", "dark"]
    assert entry["metrics"]["anomalies"] == anomalies


def test_effective_quality_drives_input_status_and_keeps_raw_metrics(tmp_path):
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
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
                       "trajectory": {"backend": "vipe"},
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
        "version": "scene-aware-flicker-v1",
        "excluded_transition_frames": [29]}
    assert row["quality"]["anomalies"]["flicker"] == flicker


def test_boundary_evidence_preserves_both_source_filenames(tmp_path):
    from video2data.common.storage.local import sha256
    from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
        _copy_evidence,
    )
    from video2data.workflows.web_video_to_dataset.dataset_bundle import _evidence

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
    evidence = _evidence(run, [row])
    assert [item["filename"] for item in evidence] == [
        "boundary_0000029.jpg", "boundary_0000030.jpg"]
    copied = _copy_evidence(tmp_path / "staging", {"evidence": evidence})
    assert len(copied) == 2
    assert {item["path"] for item in copied} == {
        f"reports/evidence/video_{sha}/analysis_30/boundary_0000029.jpg",
        f"reports/evidence/video_{sha}/analysis_30/boundary_0000030.jpg"}
    assert {item["sha256"] for item in copied} == {sha256(before), sha256(after)}


def test_evidence_reuses_duplicate_reference_and_allows_shared_basename(tmp_path):
    from video2data.common.storage.local import sha256
    from video2data.tasks.evaluation.dataset_statistics.managed_reports import (
        _copy_evidence,
    )
    from video2data.workflows.web_video_to_dataset.dataset_bundle import _evidence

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
                            {"evidence": _evidence(run, rows)})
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
    from video2data.common.storage.local import atomic_json, sha256
    from video2data.workflows.web_video_to_dataset.dataset_bundle import (
        managed_run_snapshot,
    )

    weights = tmp_path / "weights.json"
    atomic_json(weights, {"files": []})
    workflow = _run_dir(tmp_path, rows=[])
    workflow.config = {"inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                                   "sha256": "a" * 64, "kind": "video",
                                   "aliases": ["/input/a.mp4"]}],
                       "trajectory": {"backend": "vipe"},
                       "vipe": {"artifact_mode": "depth_pose",
                                "weights_manifest": str(weights)}}
    snapshot = managed_run_snapshot(workflow, None, {})
    assert snapshot["batch"]["models"]["vipe"]["weights_manifest_sha256"] == sha256(weights)


def test_cli_default_and_pure_export_only_write_sequences(tmp_path, capsys):
    from video2data.common.storage.local import atomic_json
    from video2data.scripts.pipeline.export_managed_dataset import main

    run = tmp_path / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {"inputs": []})
    atomic_json(run / "state.json", {"execution": "succeeded"})
    atomic_json(run / "reports/verification.json",
                {"cpu_processing_passed": True, "blocked_stages": [],
                 "model_verification": {"passed": True}})
    atomic_json(run / "publication.json", {})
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
    assert printed["data_format"] == "sequence-v1"
    bundle = Path(printed["dataset_dir"])
    assert (bundle / "dataset.json").is_file()
    assert not (bundle / "training").exists()
    assert not list(bundle.rglob("samples.npz"))


def test_explicit_phase1_format_is_rejected_before_workflow(
        tmp_path, monkeypatch, capsys):
    from video2data.workflows.web_video_to_dataset import dataset_bundle as bundle
    from video2data.scripts.pipeline import run_video_dataset as run_cli
    from video2data.scripts.pipeline.export_managed_dataset import export_run
    from video2data.tasks.conversion.dataset_export.sequence_bundle import (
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
            runtime, {"data_format": "phase1-v1"}, output, {})
    assert calls == []
    assert not output.exists()

    runtime_json = tmp_path / "runtime.json"
    runtime_json.write_text("{}")
    export_json = tmp_path / "export.json"
    export_json.write_text('{"data_format": "phase1-v1"}')
    monkeypatch.setattr(
        run_cli, "collect_video_inputs",
        lambda videos, template, work_root: dict(template, inputs=[]))
    code = run_cli.main(["--runtime-config", str(runtime_json),
                         "--output-profile", "zero-foundry",
                         "--export-config", str(export_json),
                         "--work-root", str(tmp_path / "work"),
                         "--video", "/input/a.mp4",
                         "--output-root", str(output)])
    assert code == 2
    assert calls == []
    assert "unsupported_data_format" in json.loads(
        capsys.readouterr().out.strip())["error"]
    assert not output.exists()

    with pytest.raises(ValueError, match="unsupported_data_format"):
        export_run(tmp_path / "processing", RUN_ID, output,
                   {"data_format": "phase1-v1"})
    assert calls == []
    assert not output.exists()

    with pytest.raises(ValueError, match="unsupported_data_format"):
        export_sequence_dataset({}, output, {"data_format": "phase1-v1"}, {})
    assert not output.exists()


def test_export_run_rejects_unsafe_or_interrupted_run(tmp_path):
    from video2data.common.storage.local import atomic_json
    from video2data.scripts.pipeline.export_managed_dataset import export_run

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
