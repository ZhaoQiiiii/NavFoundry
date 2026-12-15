"""仅视频输入的配置准备：来源、哈希、容器与处理目录边界。"""
import json
import os
import subprocess
from pathlib import Path

import pytest

from video2data.common.storage.local import read_json, sha256
from video2data.configs.sections import load_video_template
from video2data.tasks.acquisition.web_video_ingest.video_input import prepare_video_input
from video2data.video_curation.test_curation import config  # noqa: F401  (pytest fixture)
from video2data.workflows.web_video_to_dataset.workflow import validate_config

TEMPLATE = Path(__file__).resolve().parents[3] / "pipelines/video2data/configs/base.yaml"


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
    from video2data.scripts.pipeline.prepare_video import main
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


def test_annotation_without_reference_keeps_uncertain_and_observation(config, tmp_path, monkeypatch):
    from video2data.tasks.annotation.vlm_caption import annotate
    from video2data.tasks.annotation.vlm_caption.vlm_client import VLMClient

    config["gpu_enabled"] = True
    config["qwen"].update(revision="test-only", weights_manifest="test-only")
    monkeypatch.setattr("video2data.deploy.models.gpu_runtime.verify_weights", lambda path: "test-only")
    observation = dict(caption="测试视频中画面保持不变，没有观察到明显的相机运动或物体运动。",
                       short_caption="test", scene="test", objects=[], visible_actions=[],
                       completion="unknown", anomalies=[], evidence_frames=[0, 1])
    monkeypatch.setattr(VLMClient, "_post", lambda self, payload: {
        "model": "Qwen/Qwen3.5-9B",
        "choices": [{"message": {"content": json.dumps(observation)}}],
    })
    folder = tmp_path / "run/artifacts/test/qwen/attempt"
    folder.mkdir(parents=True)

    result = annotate(config["inputs"][0], dict(readable=True, pts=[0, .1]),
                      {"segments": [dict(segment_id="s1", start_frame=0, end_frame_exclusive=2)]},
                      folder, config)

    record = result["results"][0]
    assert result["execution"] == "succeeded"
    assert record["comparison"]["decision"] == "uncertain"
    assert record["comparison"]["reason"] == "no_reference_annotation"
    assert record["observation"]["caption"] == observation["caption"]
    assert read_json(folder / "s1/result.json")["comparison"]["reason"] == "no_reference_annotation"
