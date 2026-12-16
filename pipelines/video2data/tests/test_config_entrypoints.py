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

from video2data.shared.storage.local import read_json
from video2data.shared.configs.sections import load_video_template
from video2data.core.framework.config import (
    freeze_runtime,
    load_project_profile,
)
from video2data.core.framework import __main__ as framework_cli
from video2data.shared.tasks.registry import VIDEO_ORDER
from video2data.tests.test_run_config import with_sections, valid_config

ROOT = Path(__file__).resolve().parents[3]


def unified_config(tmp_path, update=None):
    config = with_sections(valid_config())
    config["common"]["run"]["work_root"] = str(tmp_path / "work")
    config["common"]["run"]["output_root"] = str(tmp_path / "out")
    config["quality"] = {"blur_variance": 50}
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
        config["register"].pop("input_dir", None)
        config["register"]["video"] = [str(video)]
        if update:
            update(config)

    return unified_config(tmp_path, update=use_video)


@pytest.mark.parametrize("workflow, root_name", [
    ("video_to_review", "work"),
])
def test_framework_extracts_only_the_selected_branch(tmp_path, workflow,
                                                     root_name):
    config = unified_config(tmp_path)
    profile, runtime = load_project_profile(config, workflow)
    assert profile["workflow"] == workflow
    assert runtime["root"] == str(tmp_path / root_name)
    assert runtime["namespace"] == "video_only_wam"
    assert runtime["gpu_enabled"] is False
    assert runtime["parameters"]["blur_variance"] == 50
    assert "minimax" not in runtime
    assert profile["stages"] == list(VIDEO_ORDER)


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
    data["common"]["qwen"]["model"] = "Qwen/Other"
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
    data["common"]["qwen"]["model"] = "Qwen/Other"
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


def test_freeze_runtime_formats_match_video_branch(tmp_path):
    config = unified_config(tmp_path)
    _, video_runtime = load_project_profile(config, "video_to_review")
    video_path = freeze_runtime(video_runtime, "video_to_review")
    assert video_path.suffix == ".json"
    assert read_json(video_path) == video_runtime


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
        "vipe": {}}
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(template))
    work = tmp_path / "legacy-work"
    assert main(["--video", str(video), "--template", str(path),
                 "--work-root", str(work)]) == 0
    assert read_json(work / "input_config.json")["inputs"][0][
        "source_kind"] == "unknown"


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
    video = yaml.safe_load(config.read_text())["register"]["video"][0]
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
        tmp_path, update=lambda c: c["common"]["run"].update(work_root=str(home)))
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
