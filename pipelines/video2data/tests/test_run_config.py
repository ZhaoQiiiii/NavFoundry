from pathlib import Path

import pytest
import yaml

from video2data.common.storage.local import read_json, sha256
from video2data.configs.run_config import (
    deep_merge,
    export_config,
    load_run_config,
    load_run_config_with_sources,
    merge_configs,
    read_config,
    run_paths,
    runtime_template,
    validate_run_config,
    validate_sequence_export_policy,
    write_resolved_config,
)


def write_config(path, text):
    path.write_text(text)
    return path


def valid_config():
    return stage_layout_config()


def stage_layout_config():
    return {
        "profile": "zero-foundry",
        "common": {
            "run": {"work_root": "/data/work", "output_root": "/data/out",
                    "namespace": "test", "gpu_enabled": True,
                    "batch_limit": 4, "annotation_workers": 1},
            "qwen": {"mode": "local",
                     "endpoint": "http://127.0.0.1:18124/v1/chat/completions",
                     "model": "Qwen/Qwen3.5-9B"},
        },
        "register": {"input_dir": "/data/in", "source_kind": "real"},
        "quality": {"blur_variance": 50, "freeze_mae": 0.25,
                    "freeze_seconds": 1, "time_gap_seconds": 1},
        "analysis": {"strategy": "scene", "detector": "content",
                     "scene_threshold": 60, "max_seconds": 20},
        "vipe": {"artifact_mode": "depth_pose", "inference_long_edge": 512,
                 "gpus": [0, 1]},
        "export": {},
    }


def test_stage_layout_compiles_to_flat_parameters():
    template = runtime_template(stage_layout_config())
    assert template["parameters"]["blur_variance"] == 50
    assert template["parameters"]["freeze_mae"] == 0.25
    assert template["parameters"]["time_gap_seconds"] == 1
    assert template["parameters"]["segmentation_strategy"] == "scene"
    assert template["parameters"]["scene_detector"] == "content"
    assert template["parameters"]["max_seconds"] == 20
    assert "phash_distance" not in template["parameters"]
    assert template["vipe"]["inference_long_edge"] == 512
    assert template["qwen"]["mode"] == "local"
    assert template["root"] == "/data/work"


def test_legacy_root_sections_are_rejected():
    config = {
        "profile": "zero-foundry",
        "run": {"work_root": "/data/work", "output_root": "/data/out",
                "namespace": "test", "gpu_enabled": True},
        "cleaning": {"quality": {"blur_variance": 50}},
        "models": {"qwen": {"mode": "local",
                            "endpoint": "http://127.0.0.1:18124/v1/chat/completions",
                            "model": "Qwen/Qwen3.5-9B"}},
        "export": {},
    }
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_register_rejects_two_input_sources():
    config = stage_layout_config()
    assert validate_run_config(config) is True
    config["register"]["video"] = ["/data/a.mp4"]
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_optional_vipe_and_register_sections_compile_empty():
    config = stage_layout_config()
    config.pop("vipe")
    config.pop("register")
    template = runtime_template(config)
    assert template["vipe"] == {}
    assert "input_dir" not in run_paths(config)



def full_config_yaml(input_dir="input", work_root="work", output_root="out",
                     namespace="test"):
    return (
        "profile: zero-foundry\n"
        "common:\n"
        f"  run: {{work_root: {work_root}, output_root: {output_root}, "
        f"namespace: {namespace}, gpu_enabled: true}}\n"
        "  qwen: {mode: local, "
        "endpoint: 'http://127.0.0.1:18124/v1/chat/completions', "
        "model: 'Qwen/Qwen3.5-9B'}\n"
        f"register: {{input_dir: {input_dir}}}\n"
        "quality: {}\n"
        "analysis: {strategy: scene, detector: content}\n"
        "vipe: {artifact_mode: depth_pose, weights_manifest: weights.json}\n"
        "export: {}\n"
    )


def test_read_config_supports_yaml_and_json(tmp_path):
    yaml_path = write_config(tmp_path / "a.yaml", "run:\n  namespace: test\n")
    json_path = write_config(tmp_path / "a.json", '{"run": {"namespace": "test"}}')
    assert read_config(yaml_path) == {"run": {"namespace": "test"}}
    assert read_config(json_path) == {"run": {"namespace": "test"}}


def test_read_config_rejects_duplicate_yaml_keys(tmp_path):
    path = write_config(tmp_path / "dup.yaml", "run:\n  namespace: a\n  namespace: b\n")
    with pytest.raises(ValueError, match="duplicate_config_key"):
        read_config(path)


def test_deep_merge_maps_and_replaces_lists():
    base = {"run": {"namespace": "a", "gpus": [0, 1]}, "list": [1, 2]}
    override = {"run": {"gpus": [1]}, "list": [3]}
    assert deep_merge(base, override) == {
        "run": {"namespace": "a", "gpus": [1]}, "list": [3]}
    assert base["run"]["gpus"] == [0, 1]


def test_overlays_apply_in_order(tmp_path):
    base = write_config(tmp_path / "base.yaml", "run:\n  namespace: base\n  batch_limit: 4\n")
    first = write_config(tmp_path / "first.yaml", "run:\n  namespace: first\n")
    second = write_config(tmp_path / "second.yaml", "run:\n  batch_limit: 8\n")
    merged = merge_configs(read_config(base), [read_config(first), read_config(second)])
    assert merged["run"] == {"namespace": "first", "batch_limit": 8}


def test_overlay_cannot_change_identity(tmp_path):
    base = write_config(
        tmp_path / "base.yaml",
        "profile: zero-foundry\n")
    overlay = write_config(tmp_path / "overlay.yaml", "profile: other-profile\n")
    with pytest.raises(ValueError, match="overlay_identity_mutation"):
        load_run_config(base, [overlay])


def test_extends_chain_merges_and_resolves_paths_per_layer(tmp_path):
    base_dir = tmp_path / "base"
    site_dir = tmp_path / "site"
    base_dir.mkdir()
    site_dir.mkdir()
    base = write_config(base_dir / "base.yaml", full_config_yaml())
    child = write_config(
        site_dir / "site.yaml",
        "extends: ../base/base.yaml\n"
        "common: {run: {work_root: site-work, namespace: site}}\n")
    config, sources = load_run_config_with_sources(child)
    assert config["common"]["run"]["namespace"] == "site"
    assert config["register"]["input_dir"] == str(base_dir / "input")
    assert config["common"]["run"]["output_root"] == str(base_dir / "out")
    assert config["common"]["run"]["work_root"] == str(site_dir / "site-work")
    assert config["vipe"]["weights_manifest"] == str(base_dir / "weights.json")
    assert "extends" not in config
    assert sources == [str(base), str(child)]


def test_extends_cycle_is_rejected(tmp_path):
    first = write_config(tmp_path / "first.yaml", "extends: second.yaml\n")
    write_config(tmp_path / "second.yaml", "extends: first.yaml\n")
    with pytest.raises(ValueError, match="config_extends_cycle"):
        load_run_config(first)


def test_extends_cannot_change_identity(tmp_path):
    base = write_config(tmp_path / "base.yaml", full_config_yaml())
    child = write_config(
        tmp_path / "child.yaml",
        "extends: base.yaml\nprofile: other-profile\n")
    with pytest.raises(ValueError, match="overlay_identity_mutation"):
        load_run_config(child)


def test_explicit_overlay_cannot_use_extends(tmp_path):
    base = write_config(tmp_path / "base.yaml", full_config_yaml())
    overlay = write_config(
        tmp_path / "overlay.yaml",
        "extends: base.yaml\ncommon: {run: {namespace: overlay}}\n")
    with pytest.raises(ValueError, match="config_extends_not_allowed_in_overlay"):
        load_run_config(base, [overlay])


def test_unknown_key_rejected():
    config = valid_config()
    config["unknown"] = 1
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_operators_resolve_to_responsibility_implementations():
    from importlib import import_module

    from video2data.tasks.registry import REGISTRY

    for name in ("register", "quality", "analysis", "vipe", "caption",
                 "semantic_gate", "segments", "publish", "verify"):
        operator = REGISTRY.get(name)
        module, attr = operator.target.split(":")
        function = getattr(import_module(module), attr)
        prefix = "video2data.core." if name in {"register", "quality", "analysis", "vipe", "segments", "publish", "verify"} else "video2data.tasks."
        assert function.__module__.startswith(prefix)


def test_qwen_model_config_survives_caption_rename():
    template = runtime_template(valid_config())
    assert template["qwen"]["mode"] == "local"


def test_managed_stage_order_is_core_only():
    from video2data.tasks.registry import (
        LEGACY_VIDEO_ORDER, VIDEO_ORDER,
    )
    from video2data.core.stages.export.managed_reports import (
        STAGE_ORDER,
    )

    assert VIDEO_ORDER == ("register", "quality", "analysis", "vipe")
    assert STAGE_ORDER == VIDEO_ORDER
    assert LEGACY_VIDEO_ORDER == (
        "register", "quality", "duplicates", "analysis", "vipe",
        "caption", "semantic_gate", "segments", "publish")


def test_removed_stages_are_absent_from_managed_order():
    from video2data.tasks.registry import VIDEO_ORDER
    from video2data.core.stages.export.managed_reports import (
        STAGE_ORDER,
    )

    for name in ("duplicates", "caption", "semantic_gate",
                 "segments", "publish"):
        assert name not in VIDEO_ORDER
        assert name not in STAGE_ORDER


def test_source_pose_stage_is_removed():
    from video2data.tasks.registry import REGISTRY, VIDEO_ORDER
    from video2data.core.stages.export.managed_reports import (
        STAGE_ORDER,
    )
    names = {operator["name"] for operator in REGISTRY.describe()}
    assert "source_pose" not in VIDEO_ORDER
    assert "source_pose" not in STAGE_ORDER
    assert "source_pose" not in names


def test_pi3_backend_config_is_rejected():
    config = valid_config()
    config["common"]["qwen"]["trajectory_backend"] = "pi3"
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_pi3_model_config_is_rejected():
    config = valid_config()
    config["common"]["qwen"]["pi3"] = {}
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_secret_rejected():
    config = valid_config()
    config["common"]["qwen"]["api_key"] = "not-allowed-in-config"
    with pytest.raises(ValueError):
        validate_run_config(config)


def test_relative_path_rejected():
    config = valid_config()
    config["register"]["input_dir"] = "relative/in"
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_vipe_gpus_require_explicit_list_and_memory_floor():
    config = valid_config()
    config["vipe"]["gpus"] = "auto"
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)
    config = valid_config()
    config["vipe"].update({"gpus": [0, 1], "min_free_memory_mb": 4096})
    assert validate_run_config(config) is True
    config["vipe"]["min_free_memory_mb"] = -1
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_omitted_format_exports_sequence():
    assert export_config(valid_config()) == {
        "output_profile": "zero-foundry", "data_format": "sequence"}
    assert validate_sequence_export_policy({"export_color": False}) == {
        "export_color": False, "data_format": "sequence"}


def test_removed_training_options_rejected_in_yaml_overlay_and_json(tmp_path):
    from video2data.configs.run_config import ConfigError

    base = write_config(tmp_path / "base.yaml", full_config_yaml())
    overlay = write_config(
        tmp_path / "overlay.yaml", "export: {history_seconds: 0.5}\n")
    with pytest.raises(ValueError, match="training_export_options_removed"):
        load_run_config(base, [overlay])

    contract = write_config(
        tmp_path / "contract.yaml",
        "contract: {depth_shape: [96, 160], depth_normalization_meters: 20, "
        "state_goal_dim: 25, training_eligible: false}\n" + full_config_yaml())
    with pytest.raises(ValueError, match="training_contract_removed"):
        load_run_config(contract)

    for option in ("history_seconds", "history_min_points",
                   "pts_tolerance_seconds", "frame_offsets_seconds"):
        with pytest.raises(ConfigError, match="training_export_options_removed"):
            validate_sequence_export_policy({option: 1})
    with pytest.raises(ConfigError, match="unsupported_data_format"):
        validate_sequence_export_policy({"data_format": "phase1-v1"})
    with pytest.raises(ConfigError, match="unsupported_data_format"):
        validate_sequence_export_policy({"data_format": "sequence-v1"})
    with pytest.raises(ConfigError, match="unsupported_data_format"):
        validate_sequence_export_policy({"data_format": "sequence-v2"})


def test_fixed_contract_cannot_change(tmp_path):
    path = write_config(tmp_path / "contract.yaml", "contract:\n  depth_shape: [64, 64]\n")
    with pytest.raises(ValueError, match="training_contract_removed"):
        load_run_config(path)


def test_export_config_and_paths():
    config = {
        "profile": "zero-foundry",
        "common": {"run": {"work_root": "/data/work",
                           "output_root": "/data/out"}},
        "register": {"input_dir": "/data/in"},
        "export": {"export_color": False, "max_gap_factor": 1.5},
    }
    assert export_config(config) == {
        "output_profile": "zero-foundry", "data_format": "sequence",
        "export_color": False, "max_gap_factor": 1.5}
    assert run_paths(config)["input_dir"] == Path("/data/in")
    assert run_paths(config)["work_root"] == Path("/data/work")
    assert run_paths(config)["output_root"] == Path("/data/out")


def test_sequence_config_inherits_single_format(tmp_path):
    root = Path(__file__).resolve().parents[3] / "pipelines/video2data/configs"
    overlay = write_config(
        tmp_path / "sequence.yaml", "export: {data_format: sequence}\n")
    config, _sources = load_run_config_with_sources(
        root / "base.yaml", [overlay])
    assert config["export"]["data_format"] == "sequence"
    assert "contract" not in config
    assert export_config(config)["data_format"] == "sequence"


def test_unknown_data_format_is_rejected():
    config = valid_config()
    config["export"] = {"data_format": "sequence-v2"}
    with pytest.raises(ValueError, match="unsupported_data_format"):
        validate_run_config(config)

    from video2data.configs.run_config import ConfigError
    with pytest.raises(ConfigError, match="unsupported_data_format"):
        export_config(dict(valid_config(),
                           export={"data_format": "sequence-v2"}))


def test_resolved_config_snapshot_has_hashes(tmp_path):
    config = {"run": {"namespace": "test"}}
    base = tmp_path / "base.yaml"
    base.write_text("run:\n  namespace: test\n")
    info = write_resolved_config(config, [base], tmp_path / "work")
    assert read_json(tmp_path / "work/run_config.resolved.json") == config
    assert info["sources"][0]["sha256"] == sha256(base)


def test_run_cli_uses_yaml_overlay_and_cli_override(tmp_path, monkeypatch, capsys):
    from video2data.scripts.pipeline import run_video_dataset as cli

    base = tmp_path / "base.yaml"
    overlay = tmp_path / "overlay.yaml"
    base.write_text(
        "profile: zero-foundry\n"
        "common:\n"
        "  run: {work_root: /data/base-work, output_root: /data/base-out, namespace: test, gpu_enabled: true}\n"
        "  qwen: {mode: local, endpoint: 'http://127.0.0.1:18124/v1/chat/completions', model: 'Qwen/Qwen3.5-9B'}\n"
        "register: {input_dir: /data/in}\n"
        "quality: {}\n"
        "analysis: {strategy: scene, detector: content, max_seconds: 20}\n"
        "vipe: {artifact_mode: depth_pose, inference_long_edge: 512, gpus: [0, 1]}\n"
        "export: {export_color: false}\n"
    )
    overlay.write_text("analysis: {max_seconds: 30}\n")
    captured = {}

    def fake_collect(videos, template, work_root):
        captured["template"] = template
        captured["work_root"] = work_root
        return dict(template, inputs=[])

    def fake_prepare(runtime, export, output, resources, run_id=None):
        captured["runtime"] = runtime
        captured["export"] = export
        return {"ok": True, "processing_complete": True,
                "sequence_available": True, "counts": {"samples": 1}}

    monkeypatch.setattr(cli, "collect_video_inputs", fake_collect)
    monkeypatch.setattr(cli, "prepare_managed_dataset", fake_prepare)
    code = cli.main([
        "--config", str(base), "--config-overlay", str(overlay),
        "--video", "/input/a.mp4", "--work-root", str(tmp_path / "work"),
        "--output-root", str(tmp_path / "out"),
    ])
    assert code == 0
    assert captured["template"]["parameters"]["max_seconds"] == 30
    assert captured["template"]["vipe"]["inference_long_edge"] == 512
    assert captured["work_root"] == tmp_path / "work"
    assert (tmp_path / "work/run_config.resolved.json").is_file()


def test_shipped_base_and_example_load():
    root = Path(__file__).resolve().parents[3] / "pipelines/video2data/configs"
    base = load_run_config(root / "base.yaml")
    assert base["profile"] == "zero-foundry"
    assert "schema_version" not in base
    assert base["common"]["run"]["namespace"] == "zerofoundry_managed"
    example, sources = load_run_config_with_sources(root / "example.yaml")
    assert example["profile"] == "zero-foundry"
    assert example["common"]["run"]["work_root"] == "/data/zerofoundry/work"
    assert example["vipe"]["gpus"] == [0, 1]
    assert sources == [str(root / "base.yaml"), str(root / "example.yaml")]


def test_legacy_identity_still_loads(tmp_path):
    legacy = write_config(
        tmp_path / "legacy.yaml",
        "schema_version: zerofoundry-managed-run-v1\n"
        "profile: zerofoundry-managed-dataset-v1\n")
    legacy.write_text(legacy.read_text() + full_config_yaml().split("\n", 1)[1])
    config = load_run_config(legacy)
    assert config["schema_version"] == "zerofoundry-managed-run-v1"
    assert config["profile"] == "zerofoundry-managed-dataset-v1"


def test_run_cli_accepts_extends_config_and_records_sources(tmp_path, monkeypatch):
    from video2data.scripts.pipeline import run_video_dataset as cli

    base = write_config(tmp_path / "base.yaml", full_config_yaml())
    child = write_config(tmp_path / "child.yaml",
                         "extends: base.yaml\ncommon: {run: {namespace: child}}\n")
    captured = {}

    def fake_collect(videos, template, work_root):
        captured["template"] = template
        return dict(template, inputs=[])

    def fake_prepare(runtime, export, output, resources, run_id=None):
        captured["runtime"] = runtime
        return {"ok": True, "processing_complete": True,
                "sequence_available": True, "counts": {"samples": 1}}

    monkeypatch.setattr(cli, "collect_video_inputs", fake_collect)
    monkeypatch.setattr(cli, "prepare_managed_dataset", fake_prepare)
    code = cli.main([
        "--config", str(child), "--video", "/input/a.mp4",
        "--work-root", str(tmp_path / "work"),
        "--output-root", str(tmp_path / "out"),
    ])
    assert code == 0
    assert captured["template"]["namespace"] == "child"
    sources = read_json(tmp_path / "work/run_config.sources.json")["sources"]
    assert [row["path"] for row in sources] == [str(base), str(child)]


def test_managed_cli_video_override_removes_input_dir_and_applies_overlay(
        tmp_path, monkeypatch):
    from video2data.scripts.pipeline import run_video_dataset as cli

    base = write_config(tmp_path / "base.yaml", full_config_yaml())
    overlay = write_config(tmp_path / "overlay.yaml",
                           "common: {run: {namespace: overlay}}\n")
    captured = {}

    def fake_collect(videos, template, work_root):
        captured["videos"] = videos
        return dict(template, inputs=[])

    def fake_prepare(runtime, export, output, resources, run_id=None):
        return {"ok": True, "processing_complete": True,
                "sequence_available": True, "counts": {"samples": 1}}

    monkeypatch.setattr(cli, "collect_video_inputs", fake_collect)
    monkeypatch.setattr(cli, "prepare_managed_dataset", fake_prepare)
    code = cli.main([
        "--config", str(base), "--config-overlay", str(overlay),
        "--video", "/input/a.mp4", "--work-root", str(tmp_path / "work"),
        "--output-root", str(tmp_path / "out"),
    ])
    assert code == 0
    assert captured["videos"] == [Path("/input/a.mp4")]
    resolved = read_json(tmp_path / "work/run_config.resolved.json")
    assert resolved["register"]["video"] == ["/input/a.mp4"]
    assert "input_dir" not in resolved["register"]
    assert resolved["common"]["run"]["namespace"] == "overlay"


def test_unversioned_data_format_matches_yaml_and_schema():
    from video2data.configs.run_config import DATA_FORMATS, DEFAULT_DATA_FORMAT

    root = Path(__file__).resolve().parents[3]
    configs = root / "pipelines/video2data/configs"
    base = load_run_config(configs / "base.yaml")
    example = load_run_config(configs / "example.yaml")
    assert DEFAULT_DATA_FORMAT == "sequence"
    assert DATA_FORMATS == ("sequence",)
    assert base["export"]["data_format"] == "sequence"
    assert example["export"]["data_format"] == "sequence"
    schema = read_json(root / "pipelines/video2data/schemas/run_config.schema.json")
    assert schema["properties"]["export"]["properties"]["data_format"][
        "enum"] == ["sequence"]


def shared_model():
    return {
        "mode": "shared",
        "endpoint": "https://models.example.internal/v1/chat/completions",
        "allowed_endpoints": ["https://models.example.internal/v1/chat/completions"],
        "model": "replace-with-verified-vision-model",
        "revision": "replace-with-deployment-version",
        "supports_vision": True,
        "supports_json_schema": True,
        "api_key_env": "PIPELINE_MODEL_API_KEY",
        "concurrency": 1,
        "max_retries": 0,
        "rpm": 30,
        "timeout_seconds": 240,
    }


def sectioned_config():
    """The optional sources/tasks/workflows sections with representative defaults."""
    lanes = ["appearance", "static_drift", "scene_change", "deformation", "penetration"]
    badcase_base = {
        "lanes": lanes, "sample_fps": 3, "max_frames": 24,
        "max_image_side": 512, "max_tokens": 1600, "workers": 12,
        "normal_policy": "no_visible_anomaly_is_not_human_approval",
        "task_completion_included": False,
    }
    criteria = {
        "overview_fps": 4, "overview_max_frames": 40, "burst_frames": 12,
        "burst_count": 3, "max_image_side": 832, "workers": 16,
        "lineage_endpoint": "http://127.0.0.1:15000",
        "model": shared_model(),
    }
    return {
        "register": {"source_kind": "generated"},
        "tasks": {
            "visual_criteria": {
                **criteria, "version": "visual-criteria-v1", "max_tokens": 2300},
            "feedback_criteria": {
                **criteria, "version": "feedback-physical-v2", "max_tokens": 3600,
                "operator": "feedback_criteria",
                "job_name": "人标分类-物理画面异常筛查"},
            "badcase_specialists": {
                "default_preset": "v1",
                "presets": {
                    "v1": {**badcase_base,
                           "version": "generated-badcases-specialist-v1"},
                    "v2": {**badcase_base,
                           "version": "generated-badcases-specialist-v2",
                           "independent_recheck_lanes": ["appearance", "deformation"]},
                    "v4": {**badcase_base,
                           "version": "generated-badcases-visibility-v4",
                           "evidence_protocol": "visibility-evidence-v4",
                           "max_image_side": 832, "verification_fps": 6,
                           "verification_max_frames": 48, "max_tokens": 2400,
                           "initial_workers": 16,
                           "always_verify_lanes": ["appearance", "deformation"]},
                },
            },
            "asset_variations": {
                "default_preset": "asset",
                "presets": {
                    "asset": {
                        "title": "普通素材变化 · 配置模板",
                        "sources": [{
                            "id": "my_asset", "label": "我的素材",
                            "path": "clips/asset.mp4",
                            "description": "the ordinary visual-art subject in the reference images",
                            "preserve": "the same subject structure and source rendering style",
                            "preserve_zh": "主体结构、构图及原画风"}],
                        "generation": {
                            "model": "minimax-h3-pro5000-1-dynamic", "seed": 2026110610,
                            "num_frames": 73, "fps": 24, "width": 768, "height": 432,
                            "steps": 4},
                        "motion_instruction": "Keep the camera fixed. ",
                        "material": [{"id": "dark_gray", "label": "深灰哑光涂装",
                                      "text": "paint the aircraft dark grey"}],
                        "background": [{"id": "sea", "label": "海面",
                                        "text": "replace the backdrop with a calm sea"}],
                        "lighting": [{"id": "soft_rain", "label": "阴天柔光",
                                      "text": "use soft overcast daylight"}],
                        "imaging": [{"id": "blur", "label": "轻度模糊"}],
                    },
                    "civilian_flight": {
                        "title": "地面飞行参考 · 背景和天气变化",
                        "sources": [{
                            "id": "my_flight", "label": "我的民用飞行素材",
                            "path": "clips/flight.mp4",
                            "description": "a small civilian quadcopter flying outdoors",
                            "preserve": "one quadcopter with rigid proportions",
                            "reference_times_s": [0, 9, 12]}],
                        "generation": {
                            "model": "minimax-h3-pro5000-1-dynamic", "seed": 2026110680,
                            "num_frames": 362, "fps": 24, "width": 768, "height": 432,
                            "steps": 4},
                        "motion_instruction": "The camera is operated from the ground. ",
                        "background": [
                            {"id": "coast_overcast", "label": "阴天海边",
                             "text": "a quiet coastal path beside a calm sea"},
                            {"id": "hills_dusk", "label": "黄昏山地",
                             "text": "grassy foothills at dusk"}],
                    },
                },
            },
            "game_art_variations": {
                "version": "game-art-showcase-1",
                "subject": "one fictional civilian propeller toy aeroplane",
                "preserve": "同一架虚构飞机道具、机翼与尾翼结构",
                "sources": [{"id": "white_model", "label": "白模小飞机",
                             "style": "a clean untextured matte-white 3D clay render",
                             "seed": 2026110691}],
                "material": [{"id": "orange", "zh": "机身改为橙色",
                              "text": "paint the fuselage vivid orange"}],
                "background": [{"id": "coast", "zh": "海岸背景",
                                "text": "replace the backdrop with a calm coast"}],
                "lighting": [{"id": "sunny", "zh": "晴天暖光",
                              "text": "use warm clear daytime illumination"}],
                "imaging": [{"id": "blur", "zh": "轻度模糊"}],
            },
            "background_studio": {
                "root": "studio", "public": "studio-public",
                "service": {
                    "origin": "https://YOUR_MAAS_HOST:8143",
                    "login_origin": "https://YOUR_MAAS_HOST:8142",
                    "preview_port": 3020, "ca_file": "certs/ca.pem"},
                "listen_host": "127.0.0.1", "allowed_hosts": [], "max_pending": 12,
                "vlm": {"enabled": False, "observer": shared_model(),
                        "rewriter": shared_model()},
            },
        },
        "workflows": {
            "video_to_review": {
                "description": "接入 → 预处理 → 分析 → ViPE → sequence 导出",
                "stages": ["register", "quality", "analysis", "vipe"],
                "runtime_overrides": {"gpu_enabled": False,
                                      "namespace": "video_only_wam",
                                      "batch_limit": 8},
            },
            "generated_video_to_review": {
                "description": "物体筛选、任务规划、Prompt、生成 → 统一视频复核流程",
                "stages": ["register", "quality", "analysis", "vipe"],
                "runtime": {
                    "root": "generation-root", "namespace": "wfzf_navgen",
                    "lineage_endpoint": "http://127.0.0.1:15000",
                    "vendor_cache": "vendor", "source_csv": "inputs/source.csv",
                    "source_csv_sha256": "a" * 64,
                    "curation_base_config": "configs/curation.json",
                    "cpu_python": "env/bin/python",
                    "qwen": {"endpoint": "http://127.0.0.1:18124/v1/chat/completions",
                             "model": "Qwen/Qwen3.5-9B", "revision": None},
                    "minimax": {
                        "python": "minimax-env/bin/python", "port": 18128,
                        "gpus": [0, 1], "model": "models/MiniMax-H3",
                        "lora": "models/lora.safetensors",
                        "weights_manifest": "weights.json",
                        "quality_debug_root": "evidence"},
                    "video": {
                        "width": 832, "height": 480, "fps": 24,
                        "denoise_steps": 8, "flow_shift": 12,
                        "audio_flow_shift": 3, "rope_enabled": False,
                        "poll_seconds": 5, "timeout": 1800, "max_wait": 3600},
                },
            },
            "mine_rosbag_to_review": {
                "description": "独立矿下分支；只共享存储和血缘，不混入视频主线",
                "runtime": {"root": "ros-root", "source": "bags/run.bag",
                            "acquisition_complete": True,
                            "topic": "/camera/image_raw"},
            },
            "caption_multisource": {
                "root": "batch",
                "datasets": [
                    {"name": "spatialvid",
                     "inputs": "batch/inputs/spatialvid/inputs.json"},
                    {"name": "internal",
                     "inputs": "batch/inputs/internal/inputs.json"},
                    {"name": "sekai_game",
                     "inputs": "batch/inputs/sekai_game/inputs.json",
                     "parameters": {"scene_detector": "adaptive",
                                    "max_seconds": 20.0}},
                ],
            },
        },
    }


def with_sections(config, sections=None):
    return deep_merge(config, sections if sections is not None else sectioned_config())


def dump_config(path, config, extends=None):
    data = dict(config)
    if extends is not None:
        data = {"extends": extends, **data}
    return write_config(path, yaml.safe_dump(data, sort_keys=False))


def test_task_nested_override_preserves_other_defaults(tmp_path):
    base_config = with_sections(valid_config())
    dump_config(tmp_path / "base.yaml", base_config)
    child = dump_config(
        tmp_path / "child.yaml",
        {"tasks": {"visual_criteria": {"workers": 4}}},
        extends="base.yaml")
    config = load_run_config(child)
    assert config["tasks"]["visual_criteria"]["workers"] == 4
    assert config["tasks"]["visual_criteria"]["overview_fps"] == 4
    assert config["tasks"]["visual_criteria"]["burst_frames"] == 12
    assert config["tasks"]["visual_criteria"]["max_tokens"] == 2300


def test_new_section_lists_replace(tmp_path):
    base_config = with_sections(valid_config())
    dump_config(tmp_path / "base.yaml", base_config)
    child = dump_config(
        tmp_path / "child.yaml",
        {"tasks": {
            "badcase_specialists": {
                "presets": {"v2": {"lanes": ["appearance", "deformation"]}}},
            "asset_variations": {
                "presets": {"asset": {"material": [
                    {"id": "navy", "label": "深蓝", "text": "paint navy"}]}}},
         },
         "workflows": {
            "caption_multisource": {"datasets": [
                {"name": "only", "inputs": "inputs/one.json"}]}}},
        extends="base.yaml")
    config = load_run_config(child)
    assert config["tasks"]["badcase_specialists"]["presets"]["v2"]["lanes"] == [
        "appearance", "deformation"]
    assert config["tasks"]["asset_variations"]["presets"]["asset"]["material"] == [
        {"id": "navy", "label": "深蓝", "text": "paint navy"}]
    assert config["workflows"]["caption_multisource"]["datasets"] == [
        {"name": "only", "inputs": str(tmp_path / "inputs/one.json")}]


def test_new_section_paths_resolve_per_declaring_layer(tmp_path):
    base_dir = tmp_path / "base"
    site_dir = tmp_path / "site"
    base_dir.mkdir()
    site_dir.mkdir()
    base_config = with_sections(valid_config())
    dump_config(base_dir / "base.yaml", base_config)
    child = dump_config(
        site_dir / "site.yaml",
        {"tasks": {"background_studio": {
            "service": {"ca_file": "certs/site.pem"}}},
         "workflows": {"caption_multisource": {"datasets": [
             {"name": "two", "inputs": "inputs/two.json"}]}}},
        extends="../base/base.yaml")
    config = load_run_config(child)

    asset = config["tasks"]["asset_variations"]["presets"]["asset"]
    assert asset["sources"][0]["path"] == str(base_dir / "clips/asset.mp4")
    studio = config["tasks"]["background_studio"]
    assert studio["root"] == str(base_dir / "studio")
    assert studio["public"] == str(base_dir / "studio-public")
    assert studio["service"]["ca_file"] == str(site_dir / "certs/site.pem")
    batch = config["workflows"]["caption_multisource"]
    assert batch["root"] == str(base_dir / "batch")
    assert batch["datasets"][0]["inputs"] == str(site_dir / "inputs/two.json")
    assert studio["service"]["origin"] == "https://YOUR_MAAS_HOST:8143"
    model = config["tasks"]["visual_criteria"]["model"]
    assert model["endpoint"] == "https://models.example.internal/v1/chat/completions"
    assert model["model"] == "replace-with-verified-vision-model"
    assert asset["material"][0]["text"] == "paint the aircraft dark grey"


def test_new_section_unknown_fields_rejected():
    for mutate in (
            lambda c: c["tasks"]["visual_criteria"].update(overiew_fps=4),
            lambda c: c["tasks"]["badcase_specialists"]["presets"]["v2"].update(
                recheck_lanes=[]),
            lambda c: c["workflows"]["video_to_review"]["runtime_overrides"].update(
                unknown=1),
            lambda c: c["register"].update(adapter="ffmpeg")):
        config = with_sections(valid_config())
        mutate(config)
        with pytest.raises(ValueError, match="run_config_schema_invalid"):
            validate_run_config(config)


def test_new_section_invalid_types_rejected():
    for mutate in (
            lambda c: c["tasks"]["visual_criteria"].update(workers="many"),
            lambda c: c["register"].update(source_kind=1),
            lambda c: c["workflows"]["caption_multisource"].update(datasets={}),
            lambda c: c["workflows"]["video_to_review"]["runtime_overrides"].update(
                gpu_enabled="no"),
            lambda c: c["tasks"]["badcase_specialists"]["presets"]["v1"].update(
                lanes=["appearance", "invented_lane"])):
        config = with_sections(valid_config())
        mutate(config)
        with pytest.raises(ValueError, match="run_config_schema_invalid"):
            validate_run_config(config)


def test_new_section_secret_rejected():
    config = with_sections(valid_config())
    config["tasks"]["visual_criteria"]["model"]["api_key"] = "not-allowed-in-config"
    with pytest.raises(ValueError):
        validate_run_config(config)


def test_unselected_workflow_missing_local_files_is_loadable(tmp_path):
    config = with_sections(valid_config())
    generation = config["workflows"]["generated_video_to_review"]["runtime"]
    generation.update(root="/does/not/exist/generation",
                      source_csv="/does/not/exist/source.csv",
                      vendor_cache="/does/not/exist/vendor",
                      curation_base_config="/does/not/exist/curation.json")
    config["workflows"]["mine_rosbag_to_review"]["runtime"].update(
        root="/does/not/exist/ros", source="/does/not/exist/run.bag")
    path = dump_config(tmp_path / "base.yaml", config)
    loaded = load_run_config(path)
    assert loaded["workflows"]["generated_video_to_review"]["runtime"]["root"] == (
        "/does/not/exist/generation")
    assert loaded["workflows"]["mine_rosbag_to_review"]["runtime"]["source"] == (
        "/does/not/exist/run.bag")
