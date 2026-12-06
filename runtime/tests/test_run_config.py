from pathlib import Path

import pytest

from common.storage.local import read_json, sha256
from drone_pipeline.configs.run_config import (
    deep_merge,
    export_config,
    load_run_config,
    merge_configs,
    read_config,
    run_paths,
    runtime_template,
    validate_run_config,
    write_resolved_config,
)


def write_config(path, text):
    path.write_text(text)
    return path


def valid_config():
    return {
        "schema_version": "zerofoundry-managed-run-v1",
        "profile": "zerofoundry-managed-dataset-v1",
        "run": {"input_dir": "/data/in", "work_root": "/data/work",
                "output_root": "/data/out", "namespace": "test",
                "gpu_enabled": True},
        "cleaning": {"quality": {}, "duplicates": {},
                     "segmentation": {"strategy": "scene", "detector": "content"}},
        "models": {"trajectory_backend": "vipe",
                   "vipe": {"artifact_mode": "depth_pose"},
                   "qwen": {"mode": "local",
                            "endpoint": "http://127.0.0.1:18124/v1/chat/completions",
                            "model": "Qwen/Qwen3.5-9B"}},
        "export": {},
    }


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
        "schema_version: zerofoundry-managed-run-v1\nprofile: zerofoundry-managed-dataset-v1\n")
    overlay = write_config(tmp_path / "overlay.yaml", "profile: other-profile\n")
    with pytest.raises(ValueError, match="overlay_identity_mutation"):
        load_run_config(base, [overlay])


def test_unknown_key_rejected():
    config = valid_config()
    config["unknown"] = 1
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_secret_rejected():
    config = valid_config()
    config["models"]["qwen"]["api_key"] = "not-allowed-in-config"
    with pytest.raises(ValueError):
        validate_run_config(config)


def test_relative_path_rejected():
    config = valid_config()
    config["run"]["input_dir"] = "relative/in"
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_vipe_gpus_require_explicit_list_and_memory_floor():
    config = valid_config()
    config["models"]["vipe"]["gpus"] = "auto"
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)
    config = valid_config()
    config["models"]["vipe"].update({"gpus": [0, 1], "min_free_memory_mb": 4096})
    assert validate_run_config(config) is True
    config["models"]["vipe"]["min_free_memory_mb"] = -1
    with pytest.raises(ValueError, match="run_config_schema_invalid"):
        validate_run_config(config)


def test_fixed_contract_cannot_change(tmp_path):
    path = write_config(tmp_path / "contract.yaml", "contract:\n  depth_shape: [64, 64]\n")
    with pytest.raises(ValueError, match="fixed_contract_not_configurable"):
        load_run_config(path)


def test_runtime_template_maps_cleaning_and_models():
    config = {
        "run": {"work_root": "/data/work", "namespace": "test",
                "gpu_enabled": True, "batch_limit": 4,
                "annotation_workers": 1},
        "cleaning": {
            "quality": {"blur_variance": 50},
            "duplicates": {"phash_distance": 8},
            "segmentation": {"strategy": "scene", "detector": "content",
                             "scene_threshold": 60, "max_seconds": 20},
        },
        "models": {
            "trajectory_backend": "vipe",
            "vipe": {"artifact_mode": "depth_pose",
                     "inference_long_edge": 512, "gpus": [0, 1]},
            "qwen": {"mode": "local", "endpoint": "http://127.0.0.1:18124/v1/chat/completions",
                     "model": "Qwen/Qwen3.5-9B"},
        },
    }
    template = runtime_template(config)
    assert template["root"] == "/data/work"
    assert template["parameters"]["blur_variance"] == 50
    assert template["parameters"]["phash_distance"] == 8
    assert template["parameters"]["segmentation_strategy"] == "scene"
    assert template["parameters"]["scene_detector"] == "content"
    assert template["parameters"]["max_seconds"] == 20
    assert "strategy" not in template["parameters"]
    assert "detector" not in template["parameters"]
    assert template["vipe"]["inference_long_edge"] == 512
    assert template["trajectory"] == {"backend": "vipe"}
    assert template["qwen"]["mode"] == "local"


def test_export_config_and_paths():
    config = {
        "profile": "zerofoundry-managed-dataset-v1",
        "run": {"input_dir": "/data/in", "work_root": "/data/work",
                "output_root": "/data/out"},
        "export": {"export_color": False, "history_seconds": 0.5},
    }
    assert export_config(config) == {
        "output_profile": "zerofoundry-managed-dataset-v1",
        "export_color": False, "history_seconds": 0.5}
    assert run_paths(config)["input_dir"] == Path("/data/in")
    assert run_paths(config)["work_root"] == Path("/data/work")
    assert run_paths(config)["output_root"] == Path("/data/out")


def test_resolved_config_snapshot_has_hashes(tmp_path):
    config = {"run": {"namespace": "test"}}
    base = tmp_path / "base.yaml"
    base.write_text("run:\n  namespace: test\n")
    info = write_resolved_config(config, [base], tmp_path / "work")
    assert read_json(tmp_path / "work/run_config.resolved.json") == config
    assert info["sources"][0]["sha256"] == sha256(base)


def test_run_cli_uses_yaml_overlay_and_cli_override(tmp_path, monkeypatch, capsys):
    from scripts.pipeline import run_video_dataset as cli

    base = tmp_path / "base.yaml"
    overlay = tmp_path / "overlay.yaml"
    base.write_text(
        "schema_version: zerofoundry-managed-run-v1\n"
        "profile: zerofoundry-managed-dataset-v1\n"
        "run: {input_dir: /data/in, work_root: /data/base-work, output_root: /data/base-out, namespace: test, gpu_enabled: true}\n"
        "cleaning: {segmentation: {strategy: scene, detector: content, max_seconds: 20}}\n"
        "models: {trajectory_backend: vipe, vipe: {artifact_mode: depth_pose, inference_long_edge: 512, gpus: [0, 1]}, qwen: {mode: local, endpoint: 'http://127.0.0.1:18124/v1/chat/completions', model: 'Qwen/Qwen3.5-9B'}}\n"
        "export: {export_color: false}\n"
    )
    overlay.write_text("cleaning: {segmentation: {max_seconds: 30}}\n")
    captured = {}

    def fake_collect(videos, template, work_root):
        captured["template"] = template
        captured["work_root"] = work_root
        return dict(template, inputs=[])

    def fake_prepare(runtime, export, output, resources, run_id=None):
        captured["runtime"] = runtime
        captured["export"] = export
        return {"ok": True, "processing_complete": True, "counts": {"samples": 1}}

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


def test_run_cli_rejects_mixed_config_modes(tmp_path, capsys):
    from scripts.pipeline import run_video_dataset as cli
    runtime = tmp_path / "runtime.json"
    runtime.write_text("{}")
    code = cli.main(["--config", str(tmp_path / "x.yaml"),
                     "--runtime-config", str(runtime),
                     "--output-root", str(tmp_path / "out")])
    assert code == 2
