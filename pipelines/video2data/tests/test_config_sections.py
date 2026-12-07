"""统一配置段读取：关键数值、默认选择与 legacy 兼容。"""
import json
from pathlib import Path

import pytest

from video2data.configs.run_config import ConfigError
from video2data.configs.sections import (
    load_batch_plan,
    load_task_settings,
    load_video_template,
)

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "pipelines/video2data/configs/base.yaml"


def test_visual_criteria_settings_keep_prompts_and_numeric_defaults():
    settings = load_task_settings(BASE, "visual_criteria")
    assert settings["version"] == "visual-criteria-v1"
    assert settings["overview_fps"] == 4
    assert settings["overview_max_frames"] == 40
    assert settings["burst_frames"] == 12
    assert settings["burst_count"] == 3
    assert settings["max_image_side"] == 832
    assert settings["max_tokens"] == 2300
    assert settings["workers"] == 16
    assert settings["lineage_endpoint"] == "http://127.0.0.1:15000"
    assert settings["model"]["model"] == "Qwen3.8-Flash-Next"
    assert settings["model"]["endpoint"] == (
        "https://175.178.162.198:8070/v1/chat/completions")
    assert settings["model"]["revision"] == "Qwen3.8-Flash-Next-maas-20261030"
    assert settings["model"]["api_key_env"] == "PIPELINE_MODEL_API_KEY"


def test_feedback_criteria_keeps_operator_and_job_name():
    settings = load_task_settings(BASE, "feedback_criteria")
    assert settings["version"] == "feedback-physical-v2"
    assert settings["operator"] == "feedback_criteria"
    assert settings["job_name"] == "人标分类-物理画面异常筛查"
    assert settings["max_tokens"] == 3600
    assert settings["workers"] == 16


def test_badcase_presets_keep_versions_and_default():
    v1 = load_task_settings(BASE, "badcase_specialists")
    assert v1["version"] == "generated-badcases-specialist-v1"
    assert v1["lanes"] == ["appearance", "static_drift", "scene_change",
                           "deformation", "penetration"]
    assert v1["sample_fps"] == 3
    assert v1["max_frames"] == 24
    assert v1["max_image_side"] == 512
    assert v1["max_tokens"] == 1600
    assert v1["workers"] == 12
    assert v1["normal_policy"] == "no_visible_anomaly_is_not_human_approval"
    assert v1["task_completion_included"] is False

    v2 = load_task_settings(BASE, "badcase_specialists", "v2")
    assert v2["version"] == "generated-badcases-specialist-v2"
    assert v2["independent_recheck_lanes"] == ["appearance", "deformation"]

    v4 = load_task_settings(BASE, "badcase_specialists", "v4")
    assert v4["version"] == "generated-badcases-visibility-v4"
    assert v4["evidence_protocol"] == "visibility-evidence-v4"
    assert v4["max_image_side"] == 832
    assert v4["verification_fps"] == 6
    assert v4["verification_max_frames"] == 48
    assert v4["max_tokens"] == 2400
    assert v4["initial_workers"] == 16
    assert v4["always_verify_lanes"] == ["appearance", "deformation"]

    with pytest.raises(ConfigError, match="unknown_badcase_specialists_preset"):
        load_task_settings(BASE, "badcase_specialists", "v3")


def test_asset_presets_keep_sources_and_list_order():
    asset = load_task_settings(BASE, "asset_variations")
    assert asset["title"] == "普通素材变化 · 配置模板"
    assert asset["sources"][0]["path"] == (
        "/absolute/path/to/civilian_art_video.mp4")
    assert asset["generation"]["seed"] == 2026110610
    assert [change["id"] for change in asset["imaging"]] == [
        "blur", "compression", "noise", "low_resolution"]

    flight = load_task_settings(BASE, "asset_variations", "civilian_flight")
    assert flight["title"] == "地面飞行参考 · 背景和天气变化"
    assert flight["sources"][0]["path"] == (
        "/absolute/path/to/civilian_ground_flight.mp4")
    assert flight["sources"][0]["reference_times_s"] == [0, 9, 12]
    assert flight["generation"]["num_frames"] == 362
    assert [change["id"] for change in flight["background"]] == [
        "coast_overcast", "hills_dusk"]
    with pytest.raises(ConfigError, match="unknown_asset_variations_preset"):
        load_task_settings(BASE, "asset_variations", "unknown")


def test_game_art_variations_keep_sources_and_changes():
    art = load_task_settings(BASE, "game_art_variations")
    assert art["version"] == "game-art-showcase-1"
    assert [source["id"] for source in art["sources"]] == [
        "white_model", "stylized", "civilian_model"]
    assert art["sources"][0]["seed"] == 2026110691
    for category in ("material", "background", "lighting", "imaging"):
        assert len(art[category]) == 4
    assert art["material"][0]["zh"] == "机身和机翼统一改为橙色"


def test_background_vlm_disabled_by_default(tmp_path):
    studio = load_task_settings(BASE, "background_studio")
    assert studio["root"] == "/absolute/path/to/background-studio"
    assert studio["public"] == "/absolute/path/to/public/background-studio"
    assert studio["service"]["origin"] == "https://YOUR_MAAS_HOST:8143"
    assert studio["service"]["login_origin"] == "https://YOUR_MAAS_HOST:8142"
    assert studio["service"]["ca_file"] == (
        "/absolute/path/to/verified-server-certificate.pem")
    assert studio["listen_host"] == "127.0.0.1"
    assert studio["max_pending"] == 12
    assert "vlm" not in studio

    child = tmp_path / "site.yaml"
    child.write_text(
        f"extends: {BASE}\n"
        "tasks:\n  background_studio:\n    vlm:\n      enabled: true\n")
    enabled = load_task_settings(child, "background_studio")
    assert enabled["vlm"]["observer"]["model"] == "Qwen3.8-Flash-Next"
    assert enabled["vlm"]["observer"]["revision"] == "maas-qwen38"
    assert enabled["vlm"]["rewriter"]["model"] == "deepseek-v4.1-flash"
    assert enabled["vlm"]["rewriter"]["accepted_response_models"] == [
        "deepseek-v4.1-flash-1017-h20"]
    assert "enabled" not in enabled["vlm"]


def test_video_template_uses_common_defaults_and_branch_overrides():
    template = load_video_template(BASE)
    assert template["root"] == "/absolute/processing"
    assert template["namespace"] == "video_only_wam"
    assert template["gpu_enabled"] is False
    assert template["lineage_endpoint"] == "http://127.0.0.1:15000"
    assert template["parameters"] == {
        "blur_variance": 50, "bright_ratio": 0.8, "dark_ratio": 0.8,
        "flicker_delta": 15, "phash_distance": 8, "time_gap_seconds": 1,
        "scene_threshold": 27, "max_seconds": 10, "freeze_mae": 0.25,
        "freeze_seconds": 1, "segmentation_strategy": "scene",
        "scene_detector": "content"}
    assert template["trajectory"] == {"backend": "vipe"}
    assert template["qwen"]["mode"] == "local"
    assert template["qwen"]["model"] == "Qwen/Qwen3.5-9B"
    assert template["vipe"]["commit"] == (
        "d48641590f1431963d7b5363b7acf7dcbea6ab4d")


def test_batch_plan_defaults_to_common_video_template():
    plan = load_batch_plan(BASE)
    assert plan["root"] == "/diff/workspace/your-new-caption-batch/process"
    assert plan["template"] == str(BASE.resolve())
    assert [dataset["name"] for dataset in plan["datasets"]] == [
        "spatialvid", "internal", "sekai_game"]
    assert plan["datasets"][2]["parameters"] == {
        "scene_detector": "adaptive", "max_seconds": 20.0}
    assert plan["datasets"][2]["pi3_sampling"] == {"max_frames": 128}


def test_derived_config_overrides_presets_and_workers(tmp_path):
    child = tmp_path / "site.yaml"
    child.write_text(
        f"extends: {BASE}\n"
        "tasks:\n"
        "  badcase_specialists:\n    default_preset: v4\n"
        "  visual_criteria:\n    workers: 8\n")
    assert load_task_settings(child, "badcase_specialists")["version"] == (
        "generated-badcases-visibility-v4")
    assert load_task_settings(child, "visual_criteria")["workers"] == 8
    assert load_task_settings(child, "visual_criteria")["overview_fps"] == 4


def test_explicit_legacy_settings_stay_readable(tmp_path):
    legacy = tmp_path / "visual_criteria.json"
    legacy.write_text(json.dumps({
        "version": "visual-criteria-v1",
        "model": {"mode": "shared", "endpoint": "https://models.example/v1",
                  "model": "legacy-model"}}))
    assert load_task_settings(legacy, "visual_criteria") == {
        "version": "visual-criteria-v1",
        "model": {"mode": "shared", "endpoint": "https://models.example/v1",
                  "model": "legacy-model"}}
    badcase = tmp_path / "generated_badcases.json"
    badcase.write_text(json.dumps({
        "version": "generated-badcases-specialist-v2", "lanes": ["appearance"]}))
    assert load_task_settings(badcase, "badcase_specialists") == {
        "version": "generated-badcases-specialist-v2", "lanes": ["appearance"]}
    with pytest.raises(ConfigError, match="preset_requires_unified_config"):
        load_task_settings(badcase, "badcase_specialists", "v2")
    with pytest.raises(ConfigError, match="unknown_task"):
        load_task_settings(BASE, "not_a_task")
    broken = tmp_path / "broken.yaml"
    broken.write_text(f"extends: {BASE}\nprofile: other-profile\n")
    with pytest.raises(ConfigError, match="overlay_identity_mutation"):
        load_task_settings(broken, "visual_criteria")
    bad_version = tmp_path / "bad-version.yaml"
    bad_version.write_text(f"extends: {BASE}\nschema_version: wrong-version\n")
    with pytest.raises(ConfigError, match="run_config_schema_invalid"):
        load_task_settings(bad_version, "visual_criteria")
