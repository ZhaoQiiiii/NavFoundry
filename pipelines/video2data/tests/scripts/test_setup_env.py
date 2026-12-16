"""Tests for the standard-library environment setup helper."""
import hashlib
import json
import os
from pathlib import Path
import sys
import types

import pytest

from video2data.core.profiles import setup_env


def test_ensure_pip_runs_ensurepip_when_missing(monkeypatch, tmp_path):
    python = tmp_path / "venv/bin/python"
    calls = []

    def fake_runner(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(returncode=0 if len(calls) > 1 else 1)

    setup_env.ensure_pip(python, runner=fake_runner)
    assert calls[0] == [str(python), "-m", "pip", "--version"]
    assert calls[1] == [str(python), "-m", "ensurepip", "--upgrade"]


def test_ensure_pip_reuses_existing_pip(tmp_path):
    python = tmp_path / "venv/bin/python"
    calls = []

    def fake_runner(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    setup_env.ensure_pip(python, runner=fake_runner)
    assert calls == [[str(python), "-m", "pip", "--version"]]


def test_setup_cpu_environment_creates_venv_and_installs_requirements(tmp_path):
    calls = []
    project_root = tmp_path / "repo"
    venv_python = project_root / ".venv/bin/python"

    def fake_runner(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    result = setup_env.setup_cpu_environment(
        project_root=project_root, runner=fake_runner)
    assert result == venv_python
    assert calls[0] == [
        sys.executable, "-m", "venv", str(project_root / ".venv")]
    assert [str(venv_python), "-m", "pip", "install", "-r",
            str(setup_env.PIPELINE_ROOT / "requirements.txt")] in calls


def test_setup_cpu_environment_verifies_imports(tmp_path):
    calls = []
    project_root = tmp_path / "repo"

    def fake_runner(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    setup_env.setup_cpu_environment(
        project_root=project_root, runner=fake_runner)
    import_commands = [command for command in calls
                       if len(command) > 2 and command[1] == "-c"]
    assert import_commands
    assert "import numpy" in import_commands[0][2]


def test_verify_cpu_imports_reports_failure(tmp_path):
    python = tmp_path / "venv/bin/python"

    def fake_runner(command, **kwargs):
        return types.SimpleNamespace(
            returncode=1, stdout="", stderr="ModuleNotFoundError: cv2")

    with pytest.raises(setup_env.SetupError, match="cv2"):
        setup_env.verify_cpu_imports(python, runner=fake_runner)


def test_check_host_reports_missing_ffmpeg(monkeypatch):
    def fake_which(name):
        return None if name == "ffmpeg" else f"/usr/bin/{name}"

    monkeypatch.setattr(setup_env.shutil, "which", fake_which)

    def fake_runner(command, **kwargs):
        if "nvidia-smi" in command[0]:
            return types.SimpleNamespace(
                returncode=0, stdout="0, Test GPU, 24576, 20000\n")
        return types.SimpleNamespace(returncode=0, stdout="libx264")

    with pytest.raises(setup_env.SetupError, match="ffmpeg"):
        setup_env.check_host(runner=fake_runner)


def test_check_host_checks_libx264_and_gpu(monkeypatch):
    monkeypatch.setattr(
        setup_env.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_runner(command, **kwargs):
        if "-encoders" in command:
            return types.SimpleNamespace(returncode=0, stdout="libx265 only")
        if "nvidia-smi" in command[0]:
            return types.SimpleNamespace(returncode=1, stdout="")
        return types.SimpleNamespace(returncode=0, stdout="ok")

    with pytest.raises(setup_env.SetupError) as error:
        setup_env.check_host(runner=fake_runner)
    message = str(error.value)
    assert "libx264" in message
    assert "nvidia-smi" in message


def test_check_host_passes_when_tools_are_available(monkeypatch):
    monkeypatch.setattr(
        setup_env.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_runner(command, **kwargs):
        if "-encoders" in command:
            return types.SimpleNamespace(
                returncode=0, stdout="libx264\nlibx265\n")
        if "nvidia-smi" in command[0]:
            return types.SimpleNamespace(
                returncode=0, stdout="0, Test GPU, 24576, 20000\n")
        return types.SimpleNamespace(returncode=0, stdout="ok")

    setup_env.check_host(runner=fake_runner)


def test_ensure_vipe_source_fetches_pinned_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_env.shutil, "which", lambda name: "/usr/bin/git")
    source_dir = tmp_path / "vipe-src"
    calls = []

    def fake_runner(command, **kwargs):
        calls.append(list(command))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    assert setup_env.ensure_vipe_source(
        source_dir, runner=fake_runner) == source_dir
    assert calls == [
        ["git", "init", str(source_dir)],
        ["git", "-C", str(source_dir), "remote", "add", "origin",
         setup_env.VIPE_REPOSITORY],
        ["git", "-C", str(source_dir), "fetch", "--depth", "1", "origin",
         setup_env.VIPE_COMMIT],
        ["git", "-C", str(source_dir), "checkout", "--detach", "FETCH_HEAD"],
    ]


def test_ensure_vipe_source_rejects_dirty_checkout(tmp_path):
    source_dir = tmp_path / "vipe-src"
    (source_dir / ".git").mkdir(parents=True)

    def fake_runner(command, **kwargs):
        if "status" in command:
            return types.SimpleNamespace(
                returncode=0, stdout=" M vipe/cli/main.py\n", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(setup_env.SetupError, match="未提交修改"):
        setup_env.ensure_vipe_source(source_dir, runner=fake_runner)


def test_ensure_vipe_toolchain_creates_conda_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(
        setup_env.shutil, "which", lambda name: "/usr/bin/conda")
    source_dir = tmp_path / "source"
    (source_dir / "envs").mkdir(parents=True)
    (source_dir / "envs/cu128.yml").write_text(
        "name: cu128\n", encoding="utf-8")
    toolchain_dir = tmp_path / "toolchain"
    calls = []

    def fake_runner(command, **kwargs):
        calls.append(list(command))
        bin_dir = toolchain_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "uv").write_text("", encoding="utf-8")
        (bin_dir / "nvcc").write_text("", encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    assert setup_env.ensure_vipe_toolchain(
        source_dir, toolchain_dir, runner=fake_runner) == toolchain_dir
    assert calls == [[
        "conda", "env", "create", "--prefix", str(toolchain_dir),
        "-f", str(source_dir / "envs/cu128.yml"),
    ]]


def test_ensure_vipe_toolchain_reuses_complete_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(
        setup_env.shutil, "which", lambda name: "/usr/bin/conda")
    toolchain_dir = tmp_path / "toolchain"
    (toolchain_dir / "bin").mkdir(parents=True)
    (toolchain_dir / "bin/uv").write_text("", encoding="utf-8")
    (toolchain_dir / "bin/nvcc").write_text("", encoding="utf-8")

    def unexpected_runner(command, **kwargs):
        raise AssertionError("complete toolchain should be reused")

    assert setup_env.ensure_vipe_toolchain(
        tmp_path / "source", toolchain_dir,
        runner=unexpected_runner) == toolchain_dir


def write_minimal_vipe_source(source_dir):
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "pyproject.toml").write_text(
        "[project]\n"
        "name = \"nvidia-vipe\"\n"
        "dependencies = [\n"
        "  \"torch>=2.7\",\n"
        "  \"torchvision\",\n"
        "  \"click>=8\",\n"
        "  \"gtsam-develop==4.3a2.dev202609030306\",\n"
        "  \"opencv-python<5\",\n"
        "]\n",
        encoding="utf-8",
    )


def test_build_vipe_requirements_filters_heavy_dependencies(tmp_path):
    write_minimal_vipe_source(tmp_path)
    requirements = setup_env.build_vipe_requirements(tmp_path)
    assert requirements == [
        "click>=8",
        "opencv-python<5",
        setup_env.VIPE_GTSAM_FALLBACK,
        "setuptools>=77",
        "wheel",
    ]


def test_detect_torch_cuda_arch_parses_nvidia_smi_output(monkeypatch):
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    calls = []

    def fake_runner(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(
            returncode=0, stdout="8.9\n8.6\n8.6\n", stderr="")

    assert setup_env.detect_torch_cuda_arch(runner=fake_runner) == "8.6 8.9"
    assert calls[0] == [
        "nvidia-smi", "--query-gpu=compute_cap",
        "--format=csv,noheader,nounits",
    ]

    def failing_runner(command, **kwargs):
        return types.SimpleNamespace(returncode=1, stdout="", stderr="nvml")

    with pytest.raises(setup_env.SetupError, match="CUDA|compute_cap|nvml"):
        setup_env.detect_torch_cuda_arch(runner=failing_runner)

    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.9")

    def unexpected_runner(command, **kwargs):
        raise AssertionError("nvidia-smi should not run when overridden")

    assert setup_env.detect_torch_cuda_arch(
        runner=unexpected_runner) == "8.9"


def test_write_weights_manifest_matches_runtime_contract(tmp_path):
    torch_cache = tmp_path / "cache/torch"
    hf_cache = tmp_path / "cache/hf"
    torch_cache.mkdir(parents=True)
    hf_cache.mkdir(parents=True)
    torch_file = torch_cache / "model.pth"
    hf_file = hf_cache / "config.json"
    torch_file.write_bytes(b"torch weights")
    hf_file.write_text("{}", encoding="utf-8")
    manifest_path = tmp_path / "weights_manifest.json"

    result = setup_env.write_weights_manifest(
        (torch_cache, hf_cache), manifest_path)
    assert result == manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest) == {"files"}
    paths = [row["path"] for row in manifest["files"]]
    assert paths == sorted(paths)
    assert all(Path(path).is_absolute() for path in paths)
    assert {
        row["path"]: row["sha256"] for row in manifest["files"]
    } == {
        str(torch_file.resolve()):
            hashlib.sha256(torch_file.read_bytes()).hexdigest(),
        str(hf_file.resolve()):
            hashlib.sha256(hf_file.read_bytes()).hexdigest(),
    }
    from video2data.shared.runtime.gpu_runtime import verify_weights

    assert verify_weights(manifest_path)


def test_write_weights_manifest_rejects_empty_cache(tmp_path):
    cache = tmp_path / "empty"
    cache.mkdir()
    manifest_path = tmp_path / "weights_manifest.json"
    with pytest.raises(setup_env.SetupError, match="权重"):
        setup_env.write_weights_manifest((cache,), manifest_path)
    assert not manifest_path.exists()


def test_base_config_resolves_vipe_defaults_to_setup_paths():
    from video2data.core.profiles.run_config import load_run_config

    repository = Path(__file__).resolve().parents[4]
    base = repository / "pipelines/video2data/configs/base.yaml"
    config = load_run_config(base)
    vipe_root = repository / "pipelines/video2data/.venvs/vipe"
    vipe = config["vipe"]
    assert Path(vipe["executable"]) == vipe_root / "bin/vipe"
    assert Path(vipe["python"]) == vipe_root / "bin/python"
    assert Path(vipe["weights_manifest"]) == (
        vipe_root / "weights_manifest.json")
    for key in ("executable", "python", "weights_manifest"):
        assert Path(vipe[key]).is_absolute()
    environment = vipe["environment"]
    assert Path(environment["TORCH_HOME"]) == vipe_root / "cache/torch"
    assert Path(environment["HF_HOME"]) == vipe_root / "cache/hf"
    assert Path(environment["TORCH_HOME"]).is_absolute()
    assert Path(environment["HF_HOME"]).is_absolute()
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"


def test_install_vipe_environment_builds_pinned_source_with_fake_runner(
        tmp_path, monkeypatch):
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.delenv("MAX_JOBS", raising=False)
    source_dir = tmp_path / "vipe-src"
    write_minimal_vipe_source(source_dir)
    toolchain_dir = tmp_path / "vipe-toolchain"
    (toolchain_dir / "bin").mkdir(parents=True)
    (toolchain_dir / "bin/uv").write_text("", encoding="utf-8")
    vipe_root = tmp_path / "vipe"
    calls = []

    def fake_runner(command, **kwargs):
        calls.append((list(command), kwargs))
        text = " ".join(str(part) for part in command)
        if "compute_cap" in text:
            return types.SimpleNamespace(
                returncode=0, stdout="8.9\n", stderr="")
        if "--clear" in command:
            (vipe_root / "bin").mkdir(parents=True, exist_ok=True)
            (vipe_root / "bin/python").write_text("", encoding="utf-8")
            (vipe_root / "bin/vipe").write_text("", encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    result = setup_env.install_vipe_environment(
        source_dir, toolchain_dir, vipe_root, runner=fake_runner)
    assert result == vipe_root

    commands = [command for command, _ in calls]
    uv = str(toolchain_dir / "bin/uv")
    python = str(vipe_root / "bin/python")
    vipe = str(vipe_root / "bin/vipe")
    assert [uv, "venv", "--clear", "--python", "3.12",
            str(vipe_root)] in commands
    assert [
        uv, "pip", "install", "--python", python,
        "--index-url", "https://download.pytorch.org/whl/cu128",
        setup_env.VIPE_TORCH, setup_env.VIPE_TORCHVISION,
    ] in commands
    requirements_path = vipe_root / "requirements.build.txt"
    requirements_text = requirements_path.read_text(encoding="utf-8")
    assert "click>=8" in requirements_text
    assert setup_env.VIPE_GTSAM_FALLBACK in requirements_text
    assert "torch" not in requirements_text
    assert "gtsam-develop==4.3a2" not in requirements_text
    assert [
        uv, "pip", "install", "--python", python,
        "-r", str(requirements_path),
    ] in commands
    assert [
        uv, "pip", "install", "--python", python,
        "--no-deps", "--no-build-isolation", str(source_dir),
    ] in commands
    pip_calls = [(command, kwargs) for command, kwargs in calls
                 if "pip" in command]
    assert pip_calls
    for command, kwargs in pip_calls:
        environment = kwargs["env"]
        assert environment["CUDA_HOME"] == str(toolchain_dir)
        assert environment["PATH"].split(os.pathsep)[0] == (
            str(toolchain_dir / "bin"))
        assert environment["MAX_JOBS"] == "4"
        assert environment["TORCH_CUDA_ARCH_LIST"] == "8.9"
        assert kwargs["log_path"] == vipe_root / "build.log"
    assert any(
        len(command) > 2 and command[1] == "-c"
        and "import torch, vipe" in command[2]
        for command, _ in calls)
    assert [vipe, "--help"] in commands


def test_vipe_environment_valid_reports_failed_cuda_check(tmp_path):
    vipe_root = tmp_path / "vipe"
    (vipe_root / "bin").mkdir(parents=True)
    (vipe_root / "bin/python").write_text("", encoding="utf-8")
    (vipe_root / "bin/vipe").write_text("", encoding="utf-8")

    def fake_runner(command, **kwargs):
        return types.SimpleNamespace(returncode=1, stdout="", stderr="no cuda")

    assert setup_env.vipe_environment_valid(
        vipe_root, runner=fake_runner) is False


def test_stage_vipe_weights_skips_valid_manifest(tmp_path):
    vipe_root = tmp_path / "vipe"
    torch_cache = vipe_root / "cache/torch"
    hf_cache = vipe_root / "cache/hf"
    torch_cache.mkdir(parents=True)
    hf_cache.mkdir(parents=True)
    (torch_cache / "model.pth").write_bytes(b"weights")
    manifest_path = setup_env.write_weights_manifest(
        (torch_cache, hf_cache), vipe_root / "weights_manifest.json")

    def unexpected_runner(command, **kwargs):
        raise AssertionError("valid manifest should skip weight warmup")

    assert setup_env.stage_vipe_weights(
        vipe_root, runner=unexpected_runner) == manifest_path


def test_stage_vipe_weights_runs_warmup_without_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    vipe_root = tmp_path / "vipe"
    (vipe_root / "bin").mkdir(parents=True)
    (vipe_root / "bin/vipe").write_text("", encoding="utf-8")
    calls = []

    def fake_runner(command, **kwargs):
        calls.append((list(command), kwargs))
        if "infer" in command:
            torch_cache = vipe_root / "cache/torch"
            hf_cache = vipe_root / "cache/hf"
            torch_cache.mkdir(parents=True, exist_ok=True)
            hf_cache.mkdir(parents=True, exist_ok=True)
            (torch_cache / "model.pth").write_bytes(b"torch")
            (hf_cache / "config.json").write_text("{}", encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    manifest_path = setup_env.stage_vipe_weights(
        vipe_root, runner=fake_runner)
    assert manifest_path == vipe_root / "weights_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 2
    ffmpeg_command = calls[0][0]
    assert ffmpeg_command[:3] == ["ffmpeg", "-v", "error"]
    assert "testsrc2=size=64x64:rate=10:duration=2.0" in ffmpeg_command
    assert "libx264" in ffmpeg_command
    infer_command, infer_kwargs = next(
        (command, kwargs) for command, kwargs in calls if "infer" in command)
    assert infer_command[:2] == [str(vipe_root / "bin/vipe"), "infer"]
    assert infer_command[infer_command.index("-p") + 1] == "default"
    assert "-o" in infer_command
    environment = infer_kwargs["env"]
    assert environment["TORCH_HOME"] == str(vipe_root / "cache/torch")
    assert environment["HF_HOME"] == str(vipe_root / "cache/hf")
    assert environment["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert environment["DO_NOT_TRACK"] == "1"
    assert "HF_HUB_OFFLINE" not in environment
    assert "TRANSFORMERS_OFFLINE" not in environment
    assert infer_kwargs["log_path"] == (
        vipe_root / "weights-download.log")


def test_stage_vipe_weights_failure_leaves_no_manifest(tmp_path):
    vipe_root = tmp_path / "vipe"
    (vipe_root / "bin").mkdir(parents=True)
    (vipe_root / "bin/vipe").write_text("", encoding="utf-8")
    manifest_path = vipe_root / "weights_manifest.json"
    manifest_path.write_text("{invalid", encoding="utf-8")

    def failing_runner(command, **kwargs):
        if "infer" in command:
            return types.SimpleNamespace(
                returncode=1, stdout="", stderr="download failed")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(setup_env.SetupError, match="权重预热失败"):
        setup_env.stage_vipe_weights(vipe_root, runner=failing_runner)
    assert not manifest_path.exists()


def test_provision_vipe_uses_repo_local_venvs(tmp_path, monkeypatch):
    project_root = tmp_path / "repo"
    venvs = project_root / "pipelines/video2data/.venvs"
    events = []

    def fake_source(source_dir, runner):
        events.append(("source", source_dir))
        return source_dir

    def fake_toolchain(source_dir, toolchain_dir, runner):
        events.append(("toolchain", source_dir, toolchain_dir))
        return toolchain_dir

    def fake_install(source_dir, toolchain_dir, vipe_root, runner):
        events.append(("install", source_dir, toolchain_dir, vipe_root))
        return vipe_root

    def fake_weights(vipe_root, runner):
        events.append(("weights", vipe_root))
        return vipe_root / "weights_manifest.json"

    monkeypatch.setattr(setup_env, "ensure_vipe_source", fake_source)
    monkeypatch.setattr(setup_env, "ensure_vipe_toolchain", fake_toolchain)
    monkeypatch.setattr(setup_env, "install_vipe_environment", fake_install)
    monkeypatch.setattr(setup_env, "stage_vipe_weights", fake_weights)
    result = setup_env.provision_vipe(project_root, runner=object())
    assert result == venvs / "vipe"
    assert events == [
        ("source", venvs / "vipe-src"),
        ("toolchain", venvs / "vipe-src", venvs / "vipe-toolchain"),
        ("install", venvs / "vipe-src", venvs / "vipe-toolchain",
         venvs / "vipe"),
        ("weights", venvs / "vipe"),
    ]


def test_verify_base_config_checks_cpu_venv_and_weights(tmp_path):
    project_root = tmp_path / "repo"
    python = project_root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    calls = []

    def fake_runner(command, **kwargs):
        calls.append((list(command), kwargs))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    setup_env.verify_base_config(project_root, runner=fake_runner)
    command, kwargs = calls[0]
    assert command[0] == str(python)
    assert command[1] == "-c"
    script = command[2]
    assert "load_run_config" in script
    assert "verify_weights" in script
    assert str(
        project_root / "pipelines/video2data/configs/base.yaml") in script
    assert str(
        project_root / "pipelines/video2data/.venvs/vipe") in script
    assert kwargs["capture"] is True


def test_verify_base_config_reports_failed_check(tmp_path):
    project_root = tmp_path / "repo"
    python = project_root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")

    def fake_runner(command, **kwargs):
        return types.SimpleNamespace(
            returncode=1, stdout="", stderr="model_weight_hash_mismatch")

    with pytest.raises(setup_env.SetupError, match="配置自检失败"):
        setup_env.verify_base_config(project_root, runner=fake_runner)


def test_main_runs_full_setup_and_prints_run_hint(monkeypatch, capsys):
    events = []

    def fake_check_host():
        events.append("host")

    def fake_setup_cpu():
        events.append("cpu")
        return Path("/tmp/repo/.venv/bin/python")

    def fake_provision():
        events.append("vipe")
        return Path("/tmp/repo/pipelines/video2data/.venvs/vipe")

    def fake_verify(project_root):
        events.append("verify")

    monkeypatch.setattr(setup_env, "check_host", fake_check_host)
    monkeypatch.setattr(setup_env, "setup_cpu_environment", fake_setup_cpu)
    monkeypatch.setattr(setup_env, "provision_vipe", fake_provision)
    monkeypatch.setattr(setup_env, "verify_base_config", fake_verify)
    assert setup_env.main([]) == 0
    assert events == ["host", "cpu", "vipe", "verify"]
    output = capsys.readouterr().out
    assert (
        "bash pipelines/video2data/scripts/run.sh --config "
        "pipelines/video2data/configs/base.yaml") in output
    assert "--video <abs.mp4>" in output
    assert "--work-root <abs-work> --output-root <abs-output>" in output


def test_main_returns_error_code_on_setup_error(monkeypatch, capsys):
    def failing_check_host():
        raise setup_env.SetupError("missing ffmpeg")

    monkeypatch.setattr(setup_env, "check_host", failing_check_host)
    assert setup_env.main([]) == 2
    assert "missing ffmpeg" in capsys.readouterr().err
