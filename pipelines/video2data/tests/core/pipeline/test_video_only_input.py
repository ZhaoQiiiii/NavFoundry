"""仅视频输入的配置准备：来源、哈希、容器与处理目录边界。"""
import json
import os
import subprocess
from pathlib import Path

import pytest

from video2data.shared.storage.local import read_json, sha256
from video2data.shared.configs.sections import load_video_template
from video2data.core.stages.register.input import prepare_video_input
from video2data.tests.fixtures.video_config import config  # noqa: F401  (pytest fixture)
from video2data.core.pipeline.workflow import validate_config

TEMPLATE = Path(__file__).resolve().parents[5] / "pipelines/video2data/shared/configs/base.yaml"


def make_video(path, duration=0.4):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         f"testsrc2=size=64x64:rate=5:duration={duration}",
         "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def template():
    return load_video_template(TEMPLATE)


def test_prepare_video_input_creates_valid_runtime_config(tmp_path):
    video = make_video(tmp_path / "clip.mp4")
    before = sha256(video)
    work_root = tmp_path / "work"

    config = prepare_video_input(video, template(), work_root)

    assert config["root"] == str(work_root.resolve())
    row, = config["inputs"]
    assert row["kind"] == "video"
    assert row["source_kind"] == "unknown"
    assert row["path"] == str(video.resolve())
    assert row["sha256"] == before
    assert row["sidecars"] == []
    assert "instruction" not in row
    assert "training_eligible" not in row
    assert sha256(video) == before
    assert validate_config(config) is config


def test_removed_trajectory_and_pi3_config_are_rejected(tmp_path):
    video = make_video(tmp_path / "clip.mp4")
    config = prepare_video_input(video, template(), tmp_path / "work")
    config["trajectory"] = {"backend": "vipe"}
    with pytest.raises(ValueError, match="trajectory_config_removed"):
        validate_config(config)
    config.pop("trajectory")
    config["pi3"] = {}
    with pytest.raises(ValueError, match="pi3_config_removed"):
        validate_config(config)


def test_spatialvid_input_is_rejected(tmp_path):
    video = make_video(tmp_path / "clip.mp4")
    config = prepare_video_input(video, template(), tmp_path / "work")
    config["inputs"][0]["kind"] = "spatialvid"
    with pytest.raises(ValueError, match="spatialvid_input_removed"):
        validate_config(config)


def test_prepare_rejects_wrong_or_undecodable_container(tmp_path):
    other = tmp_path / "clip.mkv"
    other.write_bytes(b"not an mp4")
    with pytest.raises(ValueError, match="unsupported_container"):
        prepare_video_input(other, template(), tmp_path / "work")

    fake = tmp_path / "fake.mp4"
    fake.write_text("plain text with an mp4 suffix", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported_container"):
        prepare_video_input(fake, template(), tmp_path / "work")


def test_prepare_rejects_video_inside_processing_root(tmp_path):
    work_root = tmp_path / "work"
    work_root.mkdir()
    video = make_video(work_root / "clip.mp4")
    with pytest.raises(ValueError, match="video_inside_processing_root"):
        prepare_video_input(video, template(), work_root)


def test_prepare_rejects_symlinked_video(tmp_path):
    video = make_video(tmp_path / "clip.mp4")
    link = tmp_path / "link.mp4"
    link.symlink_to(video)
    with pytest.raises(ValueError, match="video_symlink_not_allowed"):
        prepare_video_input(link, template(), tmp_path / "work")


def test_prepare_records_source_kind_and_reference_without_inventing_eligibility(tmp_path):
    video = make_video(tmp_path / "clip.mp4")
    config = prepare_video_input(video, template(), tmp_path / "work", source_kind="real",
                                 reference="沿街道向前飞行，最后停在路口上方。")
    row = config["inputs"][0]
    assert row["source_kind"] == "real"
    assert row["instruction"] == "沿街道向前飞行，最后停在路口上方。"
    assert "training_eligible" not in row

    with pytest.raises(ValueError, match="unknown_source_kind"):
        prepare_video_input(video, template(), tmp_path / "work", source_kind="synthetic")


def test_cli_writes_config_and_reuses_identical_input(tmp_path):
    from video2data.scripts.entrypoints.prepare_video import main
    video = make_video(tmp_path / "clip.mp4")
    work_root = tmp_path / "work"
    arguments = ["--video", str(video), "--template", str(TEMPLATE), "--work-root", str(work_root),
                 "--source-kind", "generated"]
    assert main(arguments) == 0
    output = work_root / "input_config.json"
    first = output.read_bytes()
    assert read_json(output)["inputs"][0]["source_kind"] == "generated"
    assert main(arguments) == 0
    assert output.read_bytes() == first



@pytest.mark.parametrize("path", ["qwen", "annotation_workers",
                                  "parameters.phash_distance"])
def test_removed_runtime_fields_fail_before_run_creation(tmp_path, path):
    from video2data.core.pipeline.workflow import Workflow
    video = make_video(tmp_path / "clip.mp4")
    config = prepare_video_input(video, template(), tmp_path / "work")
    if path == "qwen":
        config["qwen"] = {"mode": "local",
                          "endpoint": "http://127.0.0.1:9/v1/chat/completions",
                          "model": "Qwen/Qwen3.5-9B"}
    elif path == "annotation_workers":
        config["annotation_workers"] = 1
    else:
        config.setdefault("parameters", {})["phash_distance"] = 8
    with pytest.raises(ValueError, match="removed_config_field: " + path):
        Workflow(config)
    assert not (Path(config["root"]) / "runs").exists()
