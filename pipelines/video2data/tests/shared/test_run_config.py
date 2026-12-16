from pathlib import Path

import pytest
import yaml

from video2data.shared.storage.local import read_json, sha256
from video2data.core.profiles.run_config import (
    ConfigError,
    deep_merge,
    export_config,
    load_run_config,
    load_run_config_with_sources,
    merge_configs,
    read_config,
    resolve_layer_paths,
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
                    "batch_limit": 4},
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
    assert "qwen" not in template
    assert "annotation_workers" not in template
    assert template["root"] == "/data/work"


def test_legacy_root_sections_are_rejected():
    config = {
        "profile": "zero-foundry",
        "run": {"work_root": "/data/work", "output_root": "/data/out",
                "namespace": "test", "gpu_enabled": True},
        "cleaning": {"quality": {"blur_variance": 50}},
        "models": {},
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


def test_vipe_environment_paths_resolve_relative_to_config(tmp_path):
    config = {
        "vipe": {
            "environment": {
                "TORCH_HOME": "cache/torch",
                "HF_HOME": "cache/hf",
                "XDG_CACHE_HOME": "cache/xdg",
                "CUDA_HOME": "toolchain",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_ENDPOINT": "https://hf.example",
            },
        },
    }
    resolved = resolve_layer_paths(config, str(tmp_path))
    environment = resolved["vipe"]["environment"]
    assert environment["TORCH_HOME"] == str(tmp_path / "cache/torch")
    assert environment["HF_HOME"] == str(tmp_path / "cache/hf")
    assert environment["XDG_CACHE_HOME"] == str(tmp_path / "cache/xdg")
    assert environment["CUDA_HOME"] == str(tmp_path / "toolchain")
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"
    assert environment["HF_ENDPOINT"] == "https://hf.example"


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

    from video2data.core.stages.registry import REGISTRY

    for name in ("register", "quality", "analysis", "vipe", "caption",
                 "semantic_gate", "segments", "publish", "verify"):
        operator = REGISTRY.get(name)
        module, attr = operator.target.split(":")
        function = getattr(import_module(module), attr)
        prefix = "video2data.core." if name in {"register", "quality", "analysis", "vipe", "segments", "publish", "verify"} else "video2data.shared.tasks."
        assert function.__module__.startswith(prefix)


def test_runtime_template_has_no_removed_qwen_settings():
    template = runtime_template(valid_config())
    assert "qwen" not in template
    assert "annotation_workers" not in template


def test_managed_stage_order_is_core_only():
    from video2data.core.stages.registry import VIDEO_ORDER
    from video2data.core.export.reports.managed_reports import (
        STAGE_ORDER,
    )

    assert VIDEO_ORDER == ("register", "quality", "analysis", "vipe")
    assert STAGE_ORDER == VIDEO_ORDER


def test_removed_stages_are_absent_from_managed_order():
    from video2data.core.stages.registry import VIDEO_ORDER
    from video2data.core.export.reports.managed_reports import (
        STAGE_ORDER,
    )

    for name in ("duplicates", "caption", "semantic_gate",
                 "segments", "publish"):
        assert name not in VIDEO_ORDER
        assert name not in STAGE_ORDER


def test_source_pose_stage_is_removed():
    from video2data.core.stages.registry import REGISTRY, VIDEO_ORDER
    from video2data.core.export.reports.managed_reports import (
        STAGE_ORDER,
    )
    names = {operator["name"] for operator in REGISTRY.describe()}
    assert "source_pose" not in VIDEO_ORDER
    assert "source_pose" not in STAGE_ORDER
    assert "source_pose" not in names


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
    from video2data.core.profiles.run_config import ConfigError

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
        validate_sequence_export_policy({"data_format": "legacy-format"})
    with pytest.raises(ConfigError, match="unsupported_data_format"):
        validate_sequence_export_policy({"data_format": "legacy-sequence"})
    with pytest.raises(ConfigError, match="unsupported_data_format"):
        validate_sequence_export_policy({"data_format": "legacy-sequence"})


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
    root = Path(__file__).resolve().parents[4] / "pipelines/video2data/configs"
    overlay = write_config(
        tmp_path / "sequence.yaml", "export: {data_format: sequence}\n")
    config, _sources = load_run_config_with_sources(
        root / "base.yaml", [overlay])
    assert config["export"]["data_format"] == "sequence"
    assert "contract" not in config
    assert export_config(config)["data_format"] == "sequence"


def test_unknown_data_format_is_rejected():
    config = valid_config()
    config["export"] = {"data_format": "legacy-sequence"}
    with pytest.raises(ValueError, match="unsupported_data_format"):
        validate_run_config(config)

    from video2data.core.profiles.run_config import ConfigError
    with pytest.raises(ConfigError, match="unsupported_data_format"):
        export_config(dict(valid_config(),
                           export={"data_format": "legacy-sequence"}))


def test_resolved_config_snapshot_has_hashes(tmp_path):
    config = {"run": {"namespace": "test"}}
    base = tmp_path / "base.yaml"
    base.write_text("run:\n  namespace: test\n")
    info = write_resolved_config(config, [base], tmp_path / "work")
    assert read_json(tmp_path / "work/run_config.resolved.json") == config
    assert info["sources"][0]["sha256"] == sha256(base)


def test_run_cli_uses_yaml_overlay_and_cli_override(tmp_path, monkeypatch, capsys):
    from video2data.core.orch import run_video_dataset as cli

    base = tmp_path / "base.yaml"
    overlay = tmp_path / "overlay.yaml"
    base.write_text(
        "profile: zero-foundry\n"
        "common:\n"
        "  run: {work_root: /data/base-work, output_root: /data/base-out, namespace: test, gpu_enabled: true}\n"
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

    def fake_prepare(runtime, export, output, run_id=None):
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
    root = Path(__file__).resolve().parents[4] / "pipelines/video2data/configs"
    base = load_run_config(root / "base.yaml")
    assert base["profile"] == "zero-foundry"
    assert "schema_version" not in base
    assert base["common"]["run"]["namespace"] == "zerofoundry_managed"
    example, sources = load_run_config_with_sources(root / "example.yaml")
    assert example["profile"] == "zero-foundry"
    assert example["common"]["run"]["work_root"] == "/data/zerofoundry/work"
    assert example["vipe"]["gpus"] == [0, 1]
    assert sources == [str(root / "base.yaml"), str(root / "example.yaml")]


def test_legacy_schema_and_profile_are_rejected(tmp_path):
    legacy_schema = write_config(
        tmp_path / "legacy-schema.yaml",
        "schema_version: legacy-run\nprofile: zero-foundry\n")
    legacy_schema.write_text(
        legacy_schema.read_text() + full_config_yaml().split("\n", 1)[1])
    with pytest.raises(ConfigError, match="run_config_schema_invalid"):
        load_run_config(legacy_schema)

    legacy_profile = write_config(
        tmp_path / "legacy-profile.yaml",
        "profile: legacy-profile\n")
    legacy_profile.write_text(
        legacy_profile.read_text() + full_config_yaml().split("\n", 1)[1])
    with pytest.raises(ConfigError, match="unsupported profile"):
        load_run_config(legacy_profile)


def test_run_cli_accepts_extends_config_and_records_sources(tmp_path, monkeypatch):
    from video2data.core.orch import run_video_dataset as cli

    base = write_config(tmp_path / "base.yaml", full_config_yaml())
    child = write_config(tmp_path / "child.yaml",
                         "extends: base.yaml\ncommon: {run: {namespace: child}}\n")
    captured = {}

    def fake_collect(videos, template, work_root):
        captured["template"] = template
        return dict(template, inputs=[])

    def fake_prepare(runtime, export, output, run_id=None):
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
    from video2data.core.orch import run_video_dataset as cli

    base = write_config(tmp_path / "base.yaml", full_config_yaml())
    overlay = write_config(tmp_path / "overlay.yaml",
                           "common: {run: {namespace: overlay}}\n")
    captured = {}

    def fake_collect(videos, template, work_root):
        captured["videos"] = videos
        return dict(template, inputs=[])

    def fake_prepare(runtime, export, output, run_id=None):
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
    from video2data.core.profiles.run_config import DATA_FORMATS, DEFAULT_DATA_FORMAT

    root = Path(__file__).resolve().parents[4]
    configs = root / "pipelines/video2data/configs"
    base = load_run_config(configs / "base.yaml")
    example = load_run_config(configs / "example.yaml")
    assert DEFAULT_DATA_FORMAT == "sequence"
    assert DATA_FORMATS == ("sequence",)
    assert base["export"]["data_format"] == "sequence"
    assert example["export"]["data_format"] == "sequence"
    schema = read_json(root / "pipelines/video2data/shared/schemas/run_config.schema.json")
    assert schema["properties"]["export"]["properties"]["data_format"][
        "enum"] == ["sequence"]


def sectioned_config():
    return {
        "register": {"source_kind": "generated"},
        "workflows": {
            "video_to_review": {
                "description": "接入 → 预处理 → 分析 → ViPE → sequence 导出",
                "stages": ["register", "quality", "analysis", "vipe"],
                "runtime_overrides": {"gpu_enabled": False,
                                      "namespace": "video_only_wam",
                                      "batch_limit": 8},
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


def test_workflow_override_preserves_other_defaults(tmp_path):
    base_config = with_sections(valid_config())
    dump_config(tmp_path / "base.yaml", base_config)
    child = dump_config(
        tmp_path / "child.yaml",
        {"workflows": {"video_to_review": {
            "runtime_overrides": {"namespace": "child_ns"}}}},
        extends="base.yaml")
    config = load_run_config(child)
    assert config["workflows"]["video_to_review"]["runtime_overrides"][
        "namespace"] == "child_ns"
    assert config["workflows"]["video_to_review"]["runtime_overrides"][
        "batch_limit"] == 8


def test_new_section_unknown_fields_rejected():
    for mutate in (
            lambda c: c["workflows"]["video_to_review"]["runtime_overrides"].update(
                unknown=1),
            lambda c: c["register"].update(adapter="ffmpeg")):
        config = with_sections(valid_config())
        mutate(config)
        with pytest.raises(ValueError, match="run_config_schema_invalid"):
            validate_run_config(config)


def test_new_section_invalid_types_rejected():
    for mutate in (
            lambda c: c["register"].update(source_kind=1),
            lambda c: c["workflows"]["video_to_review"]["runtime_overrides"].update(
                gpu_enabled="no")):
        config = with_sections(valid_config())
        mutate(config)
        with pytest.raises(ValueError, match="run_config_schema_invalid"):
            validate_run_config(config)


@pytest.mark.parametrize("inject, path", [
    (lambda text: text.replace(
        "common:\n",
        "common:\n  qwen: {mode: local, "
        "endpoint: 'http://127.0.0.1:18124/v1/chat/completions', "
        "model: 'Qwen/Qwen3.5-9B'}\n", 1),
     "common.qwen"),
    (lambda text: text.replace(
        "gpu_enabled: true", "gpu_enabled: true, annotation_workers: 1", 1),
     "common.run.annotation_workers"),
    (lambda text: text.replace("quality: {}", "quality: {phash_distance: 8}", 1),
     "quality.phash_distance"),
    (lambda text: text + "tasks: {}\n", "tasks"),
])
def test_removed_config_fields_rejected_in_yaml(tmp_path, inject, path):
    import re
    text = inject(full_config_yaml())
    config_path = write_config(tmp_path / "removed.yaml", text)
    with pytest.raises(ValueError,
                       match=re.escape("removed_config_field: " + path)):
        load_run_config(config_path)


def test_operators_resolve_to_responsibility_implementations():
    from importlib import import_module

    from video2data.core.stages.registry import REGISTRY

    for name in ("register", "quality", "analysis", "vipe",
                 "sequence_export", "verify"):
        operator = REGISTRY.get(name)
        module, attr = operator.target.split(":")
        function = getattr(import_module(module), attr)
        assert function.__module__.startswith("video2data.core.")


def test_registry_only_lists_current_operators():
    from video2data.core.stages.registry import REGISTRY

    assert [operator["name"] for operator in REGISTRY.describe()] == [
        "register", "quality", "analysis", "vipe", "sequence_export",
        "verify"]
    assert REGISTRY.get("verify").target == (
        "video2data.core.verify.video:sequence_run_verification")


def test_shipped_configs_have_no_removed_fields():
    root = Path(__file__).resolve().parents[4] / "pipelines/video2data/configs"
    base = load_run_config(root / "base.yaml")
    example = load_run_config(root / "example.yaml")
    for config in (base, example):
        assert "qwen" not in config["common"]
        assert "annotation_workers" not in config["common"]["run"]
        assert "tasks" not in config


def test_run_config_schema_has_no_removed_legacy_definitions():
    root = Path(__file__).resolve().parents[4]
    schema = read_json(root / "pipelines/video2data/shared/schemas/run_config.schema.json")
    for name in ("modelService", "criteriaTask", "badcasePreset",
                 "variationChange", "generationParameters", "assetPreset",
                 "gameArtVariations", "backgroundStudio", "tasksSection",
                 "generationVideo", "generationMinimax"):
        assert name not in schema["$defs"]
    assert "tasks" not in schema["properties"]
    assert "qwen" not in schema["properties"]["common"]["properties"]
    assert "annotation_workers" not in (
        schema["properties"]["common"]["properties"]["run"]["properties"])
    assert "phash_distance" not in schema["$defs"]["runtimeParameters"]
    assert "phash_distance" not in schema["$defs"]["runtimeParameterMap"]["properties"]
