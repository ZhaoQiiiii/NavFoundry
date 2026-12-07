"""统一配置在 framework、仅视频入口、批次与 managed CLI 的边界。"""
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from video2data.common.storage.local import read_json
from video2data.configs.sections import load_task_settings, load_video_template
from video2data.framework.config import (
    freeze_runtime,
    load_project_profile,
)
from video2data.framework import __main__ as framework_cli
from video2data.tasks.registry import VIDEO_ORDER
from video2data.workflows.web_video_to_dataset import batch
from video2data.tests.test_run_config import sectioned_config, valid_config

ROOT = Path(__file__).resolve().parents[3]


def unified_config(tmp_path, update=None):
    config = valid_config()
    config.update(sectioned_config())
    config["run"]["work_root"] = str(tmp_path / "work")
    config["run"]["output_root"] = str(tmp_path / "out")
    config["cleaning"]["quality"] = {"blur_variance": 50}
    if update:
        update(config)
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def make_video(path):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=size=64x64:rate=5:duration=0.4",
         "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(path)],
        check=True)
    return path


def write_inputs(path, sample_id="one"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"inputs": [{
        "sample_id": sample_id, "kind": "video",
        "path": f"/data/{sample_id}.mp4", "sha256": "a" * 64}]}))


def video_config(tmp_path, update=None):
    video = make_video(tmp_path / "clip.mp4")

    def use_video(config):
        config["run"].pop("input_dir", None)
        config["run"]["video"] = [str(video)]
        if update:
            update(config)

    return unified_config(tmp_path, update=use_video)


@pytest.mark.parametrize("workflow, root_name", [
    ("video_to_review", "work"),
    ("generated_video_to_review", "generation-root"),
    ("mine_rosbag_to_review", "ros-root"),
])
def test_framework_extracts_only_the_selected_branch(tmp_path, workflow,
                                                     root_name):
    config = unified_config(tmp_path)
    profile, runtime = load_project_profile(config, workflow)
    assert profile["workflow"] == workflow
    assert runtime["root"] == str(tmp_path / root_name)
    if workflow == "video_to_review":
        assert runtime["namespace"] == "video_only_wam"
        assert runtime["gpu_enabled"] is False
        assert runtime["parameters"]["blur_variance"] == 50
        assert "minimax" not in runtime
        assert profile["stages"] == list(VIDEO_ORDER)
    elif workflow == "generated_video_to_review":
        assert runtime["minimax"]["model"] == (
            str(tmp_path / "models/MiniMax-H3"))
        assert runtime["source_csv"] == str(tmp_path / "inputs/source.csv")
        assert "parameters" not in runtime
        assert profile["stages"] == list(VIDEO_ORDER)
    else:
        assert runtime["source"] == str(tmp_path / "bags/run.bag")
        assert runtime["acquisition_complete"] is True
        assert "stages" not in profile
        assert "minimax" not in runtime


def test_framework_freezes_branch_config_and_reuses_identical_content(
        tmp_path, monkeypatch):
    config = video_config(tmp_path)
    calls = []
    real_run = subprocess.run

    def guarded_run(command, **kwargs):
        if command[0] == "ffprobe":
            return real_run(command, **kwargs)
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(framework_cli.subprocess, "run", guarded_run)
    assert framework_cli.main(
        ["inspect", "--config", str(config),
         "--workflow", "video_to_review"]) == 0
    frozen = tmp_path / "work/framework_configs/video_to_review.json"
    assert frozen.is_file()
    frozen_config = read_json(frozen)
    assert {key: value for key, value in frozen_config.items()
            if key != "inputs"} == load_video_template(config)
    assert len(frozen_config["inputs"]) == 1
    before = frozen.read_bytes()
    assert framework_cli.main(
        ["inspect", "--config", str(config),
         "--workflow", "video_to_review"]) == 0
    assert frozen.read_bytes() == before
    assert len(calls) == 2
    assert calls[0][-1] == str(frozen)


def test_framework_refuses_changed_config_without_a_new_root(
        tmp_path, monkeypatch):
    config = video_config(tmp_path)
    real_run = subprocess.run

    def guarded_run(command, **kwargs):
        if command[0] == "ffprobe":
            return real_run(command, **kwargs)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(framework_cli.subprocess, "run", guarded_run)
    framework_cli.main(["inspect", "--config", str(config),
                        "--workflow", "video_to_review"])
    frozen = tmp_path / "work/framework_configs/video_to_review.json"
    before = frozen.read_bytes()
    data = yaml.safe_load(config.read_text())
    data["models"]["qwen"]["model"] = "Qwen/Other"
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(ValueError, match="framework_config_changed_use_new_root"):
        framework_cli.main(["inspect", "--config", str(config),
                            "--workflow", "video_to_review"])
    assert frozen.read_bytes() == before


def test_framework_resume_uses_frozen_config_after_base_change(
        tmp_path, monkeypatch):
    config = video_config(tmp_path)
    calls = []
    real_run = subprocess.run

    def guarded_run(command, **kwargs):
        if command[0] == "ffprobe":
            return real_run(command, **kwargs)
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(framework_cli.subprocess, "run", guarded_run)
    framework_cli.main(["inspect", "--config", str(config),
                        "--workflow", "video_to_review"])
    frozen = tmp_path / "work/framework_configs/video_to_review.json"
    before = frozen.read_bytes()
    data = yaml.safe_load(config.read_text())
    data["models"]["qwen"]["model"] = "Qwen/Other"
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    run_id = str(uuid.uuid4())
    assert framework_cli.main(
        ["resume", "--config", str(config), "--workflow", "video_to_review",
         "--run-id", run_id]) == 0
    assert frozen.read_bytes() == before
    command = calls[-1]
    assert command[command.index("--config") + 1] == str(frozen)


def test_invalid_stage_order_fails_before_writing(tmp_path):
    def reverse(config):
        config["workflows"]["video_to_review"]["stages"] = list(
            reversed(VIDEO_ORDER))
    config = unified_config(tmp_path, update=reverse)
    with pytest.raises(
            ValueError,
            match="video_workflow_requires_preprocess_align_annotate_segment_order"):
        framework_cli.main(["run", "--config", str(config),
                            "--workflow", "video_to_review"])
    assert not (tmp_path / "work/framework_configs").exists()


def test_missing_generated_runtime_field_fails_before_writing(tmp_path):
    def drop(config):
        del config["workflows"]["generated_video_to_review"]["runtime"][
            "minimax"]["model"]
    config = unified_config(tmp_path, update=drop)
    with pytest.raises(ValueError,
                       match="missing_generated_minimax_runtime_field"):
        load_project_profile(config, "generated_video_to_review")
    assert not (tmp_path / "generation-root").exists()


def test_missing_ros_runtime_field_fails_before_writing(tmp_path):
    def drop(config):
        del config["workflows"]["mine_rosbag_to_review"]["runtime"]["source"]
    config = unified_config(tmp_path, update=drop)
    with pytest.raises(ValueError, match="missing_ros_runtime_field"):
        load_project_profile(config, "mine_rosbag_to_review")
    assert not (tmp_path / "ros-root").exists()


def test_freeze_runtime_formats_match_each_branch(tmp_path):
    config = unified_config(tmp_path)
    _, video_runtime = load_project_profile(config, "video_to_review")
    video_path = freeze_runtime(video_runtime, "video_to_review")
    assert video_path.suffix == ".json"
    assert read_json(video_path) == video_runtime
    _, ros_runtime = load_project_profile(config, "mine_rosbag_to_review")
    ros_path = freeze_runtime(ros_runtime, "mine_rosbag_to_review")
    assert ros_path.suffix == ".yaml"
    assert yaml.safe_load(ros_path.read_text(encoding="utf-8")) == ros_runtime


def test_prepare_video_uses_unified_source_kind_and_cli_override(tmp_path):
    from video2data.scripts.pipeline.prepare_video import main
    video = make_video(tmp_path / "clip.mp4")
    config = unified_config(tmp_path)
    work = tmp_path / "video-work"
    assert main(["--video", str(video), "--template", str(config),
                 "--work-root", str(work)]) == 0
    assert read_json(work / "input_config.json")["inputs"][0][
        "source_kind"] == "generated"
    explicit = tmp_path / "video-work-2"
    assert main(["--video", str(video), "--template", str(config),
                 "--work-root", str(explicit),
                 "--source-kind", "real"]) == 0
    assert read_json(explicit / "input_config.json")["inputs"][0][
        "source_kind"] == "real"


def test_prepare_video_keeps_legacy_json_template_behavior(tmp_path):
    from video2data.scripts.pipeline.prepare_video import main
    video = make_video(tmp_path / "clip.mp4")
    template = {
        "root": "/old", "namespace": "old", "gpu_enabled": False,
        "lineage_endpoint": "http://127.0.0.1:15000", "parameters": {},
        "qwen": {"mode": "local",
                 "endpoint": "http://127.0.0.1:18124/v1/chat/completions",
                 "model": "Qwen/Qwen3.5-9B"},
        "vipe": {}, "trajectory": {"backend": "vipe"}}
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(template))
    work = tmp_path / "legacy-work"
    assert main(["--video", str(video), "--template", str(path),
                 "--work-root", str(work)]) == 0
    assert read_json(work / "input_config.json")["inputs"][0][
        "source_kind"] == "unknown"


def test_unified_batch_plan_feeds_group_config(tmp_path, monkeypatch):
    config = unified_config(tmp_path)
    for name in ("spatialvid", "internal", "sekai_game"):
        write_inputs(tmp_path / "batch/inputs" / name / "inputs.json")
    captured = []

    def fake_initialize(cfg):
        captured.append(cfg)
        return {"run_id": "00000000-0000-0000-0000-000000000001"}

    monkeypatch.setattr(batch, "initialize", fake_initialize)
    jobs = batch.prepare(config)
    assert [job["name"] for job in jobs] == [
        "spatialvid", "internal", "sekai_game"]
    sekai = captured[2]
    assert sekai["root"] == str(tmp_path / "batch/sekai_game")
    assert sekai["parameters"]["scene_detector"] == "adaptive"
    assert sekai["parameters"]["max_seconds"] == 20.0
    assert sekai["parameters"]["blur_variance"] == 50
    assert sekai["qwen"]["model"] == "Qwen/Qwen3.5-9B"
    assert sekai["vipe"]["artifact_mode"] == "depth_pose"
    assert sekai["inputs"][0]["sample_id"] == "one"
    assert sekai["dataset_group"] == "sekai_game"
    assert sekai["batch_limit"] == 64
    assert sekai["annotation_workers"] == 2


def test_framework_materializes_video_inputs_before_freeze(tmp_path, monkeypatch):
    config = video_config(tmp_path)
    calls = []
    real_run = subprocess.run

    def guarded_run(command, **kwargs):
        if command[0] == "ffprobe":
            return real_run(command, **kwargs)
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(framework_cli.subprocess, "run", guarded_run)
    assert framework_cli.main(
        ["inspect", "--config", str(config),
         "--workflow", "video_to_review"]) == 0
    frozen_path = tmp_path / "work/framework_configs/video_to_review.json"
    frozen = read_json(frozen_path)
    video = yaml.safe_load(config.read_text())["run"]["video"][0]
    assert frozen["inputs"][0]["path"] == video
    assert frozen["inputs"][0]["sample_id"].startswith("video_")
    assert calls[-1][calls[-1].index("--config") + 1] == str(frozen_path)


def test_framework_video_inspect_consumes_the_frozen_branch_config(
        tmp_path, capfd):
    config = video_config(tmp_path)
    assert framework_cli.main(
        ["inspect", "--config", str(config),
         "--workflow", "video_to_review"]) == 0
    output = json.loads(capfd.readouterr().out.strip())
    assert output["gpu_enabled"] is False
    assert output["inputs"][0]["exists"] is True
    assert output["inputs"][0]["hash_matches"] is True


def test_framework_video_rejects_unsafe_root_before_writing(
        tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    config = video_config(
        tmp_path, update=lambda c: c["run"].update(work_root=str(home)))
    real_run = subprocess.run

    def guarded_run(command, **kwargs):
        if command[0] == "ffprobe":
            return real_run(command, **kwargs)
        pytest.fail("invalid root must not start a subprocess")

    monkeypatch.setattr(framework_cli.subprocess, "run", guarded_run)
    with pytest.raises(ValueError, match="unsafe_processing_root"):
        framework_cli.main(["inspect", "--config", str(config),
                            "--workflow", "video_to_review"])
    assert not (home / "framework_configs").exists()


def test_generated_runtime_requires_qwen_revision_before_writing(tmp_path):
    def drop(config):
        del config["workflows"]["generated_video_to_review"]["runtime"][
            "qwen"]["revision"]
    config = unified_config(tmp_path, update=drop)
    with pytest.raises(ValueError,
                       match="missing_generated_qwen_runtime_field"):
        load_project_profile(config, "generated_video_to_review")
    assert not (tmp_path / "generation-root").exists()


def test_visual_criteria_fails_before_creating_root(tmp_path):
    from video2data.workflows.web_video_to_dataset import (
        visual_criteria as visual,
    )
    human = tmp_path / "human.json"
    human.write_text(json.dumps({"rows": []}))
    broken = tmp_path / "broken.yaml"
    broken.write_text(
        f"extends: {ROOT / 'pipelines/video2data/configs/base.yaml'}\n"
        "tasks:\n  visual_criteria:\n    workers: many\n")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        visual.prepare(out, human, tmp_path / "videos", settings_path=broken)
    assert not out.exists()


def test_badcase_fails_before_creating_root(tmp_path):
    from video2data.workflows.web_video_to_dataset import (
        badcase_specialists as badcase,
    )
    broken = tmp_path / "broken.yaml"
    broken.write_text(
        f"extends: {ROOT / 'pipelines/video2data/configs/base.yaml'}\n"
        "tasks:\n  badcase_specialists:\n    presets:\n"
        "      v1:\n        sample_fps: 20\n")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"root": str(tmp_path), "jobs": []}))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="invalid_sampling_config"):
        badcase.prepare(out, plan, settings_path=broken, preset="v1")
    assert not out.exists()


def test_batch_main_accepts_unified_plan(tmp_path, monkeypatch, capsys):
    config = unified_config(tmp_path)
    for name in ("spatialvid", "internal", "sekai_game"):
        write_inputs(tmp_path / "batch/inputs" / name / "inputs.json")
    monkeypatch.setattr(
        batch, "initialize",
        lambda cfg: {"run_id": "00000000-0000-0000-0000-000000000003"})
    monkeypatch.setattr(sys, "argv",
                        ["batch", "prepare", "--plan", str(config)])
    batch.main()
    jobs = json.loads(capsys.readouterr().out)
    assert [job["name"] for job in jobs] == [
        "spatialvid", "internal", "sekai_game"]


def test_legacy_batch_plan_and_group_template_still_work(tmp_path, monkeypatch):
    template = {
        "root": "/old", "namespace": "old", "gpu_enabled": False,
        "lineage_endpoint": "http://127.0.0.1:15000",
        "parameters": {"blur_variance": 50},
        "qwen": {"mode": "local",
                 "endpoint": "http://127.0.0.1:18124/v1/chat/completions",
                 "model": "Qwen/Qwen3.5-9B"},
        "vipe": {"artifact_mode": "depth_pose"},
        "trajectory": {"backend": "vipe"}}
    shared = tmp_path / "template.json"
    shared.write_text(json.dumps(template))
    grouped = tmp_path / "group.json"
    grouped.write_text(json.dumps(dict(
        template, qwen={**template["qwen"], "model": "Qwen/Group"})))
    write_inputs(tmp_path / "one/inputs.json")
    write_inputs(tmp_path / "two/inputs.json")
    plan = {
        "root": str(tmp_path / "legacy"), "template": str(shared),
        "datasets": [
            {"name": "one", "inputs": str(tmp_path / "one/inputs.json")},
            {"name": "two", "inputs": str(tmp_path / "two/inputs.json"),
             "template": str(grouped),
             "parameters": {"max_seconds": 30.0}}]}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    captured = []
    monkeypatch.setattr(
        batch, "initialize",
        lambda cfg: captured.append(cfg) or {
            "run_id": "00000000-0000-0000-0000-000000000002"})
    batch.prepare(plan_path)
    assert captured[0]["qwen"]["model"] == "Qwen/Qwen3.5-9B"
    assert captured[1]["qwen"]["model"] == "Qwen/Group"
    assert captured[1]["parameters"]["max_seconds"] == 30.0


def test_feedback_wrapper_selects_feedback_task_and_keeps_user_settings(
        tmp_path):
    fake = tmp_path / "fake-python"
    args_file = tmp_path / "args.txt"
    fake.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$ARGS_FILE"\n')
    fake.chmod(0o755)
    user_settings = str(tmp_path / "user.yaml")
    env = {**os.environ, "PIPELINE_PYTHON": str(fake),
           "ARGS_FILE": str(args_file)}
    result = subprocess.run(
        ["bash", str(ROOT / "pipelines/video2data/scripts/feedback/run_feedback_screening.sh"),
         "--settings", user_settings],
        env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args = args_file.read_text().splitlines()
    assert args[:2] == [
        "-m", "video2data.workflows.web_video_to_dataset.visual_criteria"]
    assert args.count("--task") == 1
    assert args[args.index("--task") + 1] == "feedback_criteria"
    assert args.count("--settings") == 1
    assert args[args.index("--settings") + 1] == user_settings
    assert not any("configs/tasks" in arg for arg in args)


def test_asset_wrapper_forwards_preset_and_required_paths(tmp_path):
    fake = tmp_path / "fake-python"
    calls_file = tmp_path / "calls.txt"
    fake.write_text('#!/bin/sh\nprintf \'CALL\\n\' >> "$CALLS_FILE"\n'
                    'printf \'%s\\n\' "$@" >> "$CALLS_FILE"\n')
    fake.chmod(0o755)
    env = {**os.environ, "PIPELINE_PYTHON": str(fake),
           "CALLS_FILE": str(calls_file)}
    result = subprocess.run(
        ["bash", str(ROOT / "pipelines/video2data/scripts/generation/run_asset_variations.sh"),
         "--config", str(tmp_path / "asset.yaml"),
         "--service-profile", str(tmp_path / "service.json"),
         "--root", str(tmp_path / "batch"),
         "--public", str(tmp_path / "public"),
         "--preset", "civilian_flight"],
        env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    logged = calls_file.read_text().splitlines()
    assert "--preset" in logged
    assert logged[logged.index("--preset") + 1] == "civilian_flight"
    assert "--service-profile" in logged
    assert "--config" in logged


def test_badcase_prepare_selects_preset_and_rejects_unknown(
        tmp_path, monkeypatch):
    from video2data.workflows.web_video_to_dataset import (
        badcase_specialists as badcase,
    )
    calls = {}
    real = badcase.load_task_settings

    def spy(path, task, preset=None):
        calls.update(path=path, task=task, preset=preset)
        return real(path, task, preset)

    monkeypatch.setattr(badcase, "load_task_settings", spy)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"root": str(tmp_path), "jobs": []}))
    (tmp_path / "jobs.json").write_text(json.dumps({"jobs": []}))
    with pytest.raises(ValueError, match="invalid_sample_selection"):
        badcase.prepare(tmp_path / "out", plan, preset="v4")
    assert calls["task"] == "badcase_specialists"
    assert calls["preset"] == "v4"
    legacy = tmp_path / "legacy-badcase.json"
    legacy.write_text(json.dumps({
        "version": "generated-badcases-specialist-v1"}))
    with pytest.raises(ValueError, match="preset_requires_unified_config"):
        badcase.prepare(
            tmp_path / "out2", plan, settings_path=legacy, preset="v2")


def test_badcase_cli_rejects_unknown_preset_before_side_effects(
        tmp_path, monkeypatch, capsys):
    from video2data.workflows.web_video_to_dataset import (
        badcase_specialists as badcase,
    )
    monkeypatch.setattr(sys, "argv", [
        "badcase_specialists", "prepare", "--root", str(tmp_path / "out"),
        "--plan", str(tmp_path / "plan.json"), "--preset", "v3"])
    with pytest.raises(SystemExit) as error:
        badcase.main()
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_visual_criteria_prepare_selects_task_and_cli_limits_choices(
        tmp_path, monkeypatch, capsys):
    from video2data.workflows.web_video_to_dataset import (
        visual_criteria as visual,
    )
    human = tmp_path / "human.json"
    human.write_text(json.dumps({"rows": []}))
    calls = {}
    real = visual.load_task_settings

    def spy(path, task, preset=None):
        calls.update(path=path, task=task, preset=preset)
        return real(path, task, preset)

    monkeypatch.setattr(visual, "load_task_settings", spy)
    with pytest.raises(ValueError, match="no_selected_samples"):
        visual.prepare(tmp_path / "out", human, tmp_path / "videos",
                       settings_path=ROOT / "pipelines/video2data/configs/base.yaml",
                       task="feedback_criteria")
    assert calls["task"] == "feedback_criteria"
    assert calls["path"] == ROOT / "pipelines/video2data/configs/base.yaml"
    calls.clear()
    legacy = tmp_path / "legacy-visual.json"
    legacy.write_text(json.dumps(load_task_settings(
        ROOT / "pipelines/video2data/configs/base.yaml", "visual_criteria")))
    with pytest.raises(ValueError, match="no_selected_samples"):
        visual.prepare(tmp_path / "out", human, tmp_path / "videos",
                       settings_path=legacy)
    assert calls["task"] == "visual_criteria"
    monkeypatch.setattr(sys, "argv", [
        "visual_criteria", "prepare", "--root", str(tmp_path / "out"),
        "--human", str(human), "--videos", str(tmp_path / "videos"),
        "--task", "badcase_specialists"])
    with pytest.raises(SystemExit) as error:
        visual.main()
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
