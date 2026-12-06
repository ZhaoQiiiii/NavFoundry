"""Managed profile CLI/preflight: legacy path unchanged, no old WAM/VLA derivation."""
import json
from pathlib import Path

import pytest

from common.storage.local import read_json
from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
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
    from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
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
    from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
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
                              "counts": {"samples": 1}}) == 1
    assert managed_exit_code({"ok": True, "processing_complete": True,
                              "counts": {"samples": 0}}) == 1
    assert managed_exit_code({"ok": True, "processing_complete": True,
                              "counts": {"samples": 1}}) == 0


def test_old_profile_and_cli_are_unchanged(tmp_path, monkeypatch, capsys):
    from scripts.pipeline import run_video_dataset as cli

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
    from scripts.pipeline import run_video_dataset as cli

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
                "counts": {"samples": 1}, "dataset_dir": str(output)}

    monkeypatch.setattr(cli, "prepare_managed_dataset", managed)
    code = cli.main(["--runtime-config", str(runtime),
                     "--output-profile", "zerofoundry-managed-dataset-v1",
                     "--export-config", str(export_config),
                     "--work-root", str(tmp_path / "processing"),
                     "--video", "/input/a.mp4", "--output-root", str(output)])
    assert code == 0
    assert len(managed_calls) == 1
    assert managed_calls[0][1]["export_color"] is False
    assert json.loads(capsys.readouterr().out.strip())["dataset_dir"] == str(output)


def test_managed_cli_rejects_conflicting_inputs(tmp_path, monkeypatch, capsys):
    from scripts.pipeline import run_video_dataset as cli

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
    assert "error" in json.loads(capsys.readouterr().out.strip())


def test_collect_video_inputs_dedupes_by_content_and_enforces_batch_limit(tmp_path):
    import shutil

    import cv2
    import numpy as np

    from drone_pipeline.tasks.acquisition.web_video_ingest.video_input import (
        collect_video_inputs,
        input_videos,
    )

    template_path = (Path(__file__).resolve().parents[1]
                     / "drone_pipeline/configs/tasks/wam_video.example.json")
    template = json.loads(template_path.read_text())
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

    from common.storage.local import atomic_json, sha256
    from drone_pipeline.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
        write_prediction,
    )
    from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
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
                                    {"export_color": False, "history_seconds": 0.5,
                                     "pts_tolerance_seconds": 0.04,
                                     "max_gap_factor": 1.5})
    assert snapshot["processing_complete"] is True
    assert snapshot["batch"]["failure_state"] == "none"
    assert snapshot["reports"]["inputs"][0]["status"] == "succeeded"
    assert len(snapshot["clips"]) == 1
    clip = snapshot["clips"][0]
    assert clip["source_frame_range"] == [0, count]
    assert clip["depth"].shape == (count, 4, 5)
    assert clip["scale_status"] == "predicted_metric"
    assert clip["geometry_status"] in {"needs_review", "checked"}

    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "config.json", config)
    atomic_json(run / "state.json", {"run_id": RUN_ID, "execution": "succeeded"})
    atomic_json(run / "reports/verification.json",
                {"cpu_processing_passed": True, "blocked_stages": [],
                 "model_verification": {"passed": True}})
    atomic_json(run / "publication.json", {"dataset_version": "review_fixture"})
    from scripts.pipeline.export_managed_dataset import export_run
    result = export_run(tmp_path, RUN_ID, tmp_path / "output",
                        {"export_color": False, "history_seconds": 0.5,
                         "pts_tolerance_seconds": 0.04, "max_gap_factor": 1.5})
    assert result["status"] == "created"
    assert result["counts"]["clips"] == 1
    training = read_json(Path(result["dataset_dir"]) / "training/dataset.json")
    assert training["clips"][0]["geometry_status"] in {"needs_review", "checked"}
    from drone_pipeline.tasks.evaluation.manifest_validate.managed_bundle import (
        verify_managed_dataset,
    )
    assert verify_managed_dataset(Path(result["dataset_dir"]))["passed"] is True


def _run_dir(tmp_path, rows=None, state=None):
    from types import SimpleNamespace

    from common.storage.local import atomic_json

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
    from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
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


def test_mid_run_stage_failure_still_reports_executed_stages(tmp_path):
    from common.storage.local import atomic_json
    from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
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
    from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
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


def test_snapshot_records_weights_manifest_digest(tmp_path):
    from common.storage.local import atomic_json, sha256
    from drone_pipeline.workflows.web_video_to_dataset.dataset_bundle import (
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


def test_export_run_rejects_unsafe_or_interrupted_run(tmp_path):
    from common.storage.local import atomic_json
    from scripts.pipeline.export_managed_dataset import export_run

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
