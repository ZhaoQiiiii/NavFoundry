"""统一配置段读取：视频模板。"""
from pathlib import Path

from video2data.shared.configs.sections import load_video_template

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "pipelines/video2data/shared/configs/base.yaml"


def test_video_template_uses_common_defaults_and_branch_overrides():
    template = load_video_template(BASE)
    assert template["root"] == "/absolute/processing"
    assert template["namespace"] == "video_only_wam"
    assert template["gpu_enabled"] is False
    assert template["lineage_endpoint"] == "http://127.0.0.1:15000"
    assert template["parameters"] == {
        "blur_variance": 50, "bright_ratio": 0.8, "dark_ratio": 0.8,
        "flicker_delta": 15, "time_gap_seconds": 1,
        "scene_threshold": 27, "max_seconds": 10, "freeze_mae": 0.25,
        "freeze_seconds": 1, "segmentation_strategy": "scene",
        "scene_detector": "content"}
    assert template["qwen"]["mode"] == "local"
    assert template["qwen"]["model"] == "Qwen/Qwen3.5-9B"
    assert template["vipe"]["commit"] == (
        "d48641590f1431963d7b5363b7acf7dcbea6ab4d")
