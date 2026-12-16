"""Host entrypoints live in scripts; Python CLIs live in core."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPOSITORY = Path(__file__).resolve().parents[4]
SCRIPTS = REPOSITORY / "pipelines/video2data/scripts"
CORE_MODULES = [
    "video2data.core.orch.run_video_dataset",
    "video2data.core.export.managed_dataset",
    "video2data.core.export.timing",
    "video2data.core.stages.register.prepare_video",
    "video2data.core.verify.manual_stage_smoke",
    "video2data.core.verify.video_motion_benchmark",
]


def test_scripts_directory_contains_only_setup_and_run():
    assert sorted(p.name for p in SCRIPTS.iterdir()
                  if p.name != "__pycache__") == ["run.sh", "setup.sh"]


@pytest.mark.parametrize("script", ["setup.sh", "run.sh"])
def test_shell_entrypoint_help_from_another_directory(script, tmp_path):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PIPELINE_PYTHON"] = sys.executable
    result = subprocess.run(
        ["bash", str(SCRIPTS / script), "--help"], cwd=tmp_path,
        env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_shell_scripts_are_syntactically_valid():
    paths = sorted(SCRIPTS.glob("*.sh"))
    for path in paths:
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_shell_entrypoints_reference_importable_modules():
    import re

    modules = set()
    for path in SCRIPTS.rglob("*.sh"):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"-m\s+(video2data\.[A-Za-z0-9_.]+)", text):
            modules.add(match.group(1))
    assert "video2data.core.orch.run_video_dataset" in modules
    for name in sorted(modules):
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            spec = None
        assert spec is not None, name


@pytest.mark.parametrize("module", CORE_MODULES)
def test_core_cli_modules_show_help_from_another_directory(module, tmp_path):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        f"{REPOSITORY / 'pipelines'}:{REPOSITORY}")
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"], cwd=tmp_path,
        env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_vipe_entry_prefers_official_package(tmp_path):
    from video2data.core.stages.vipe import vipe

    package = tmp_path / "vipe" / "cli"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "main.py").write_text('print("official_package_selected")')
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tmp_path)
    environment.pop("HF_HUB_OFFLINE", None)
    result = subprocess.run(
        [sys.executable, str(Path(vipe.__file__).with_name("vipe_entry.py"))],
        env=environment, capture_output=True, text=True)
    assert result.returncode == 0
    assert "official_package_selected" in result.stdout
