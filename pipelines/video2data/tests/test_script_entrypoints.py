"""分类后的入口应能从任意目录找到本仓库源码。"""
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPOSITORY = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("script", [
    "pipeline/run_stage.sh",
    "pipeline/prepare_samples.sh",
    "pipeline/import_video_report.sh",
    "review/serve_results.sh",
])
def test_shell_entrypoint_finds_runtime_from_another_directory(script, tmp_path):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PIPELINE_PYTHON"] = sys.executable
    arguments = ["--help"]
    result = subprocess.run(
        ["bash", str(REPOSITORY / "pipelines" / "video2data" / "scripts" / script), *arguments],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


@pytest.mark.parametrize("script", [
    "validation/manual_stage_smoke.py",
    "reports/export_timing.py",
])
def test_python_entrypoint_finds_runtime_from_another_directory(script, tmp_path):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(REPOSITORY / "pipelines" / "video2data" / "scripts" / script), "--help"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30,
    )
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


def test_shell_entrypoints_reference_importable_modules():
    import importlib.util
    import re

    modules = set()
    scripts = REPOSITORY / "pipelines/video2data/scripts"
    for path in scripts.rglob("*.sh"):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"-m\s+(video2data\.[A-Za-z0-9_.]+)", text):
            modules.add(match.group(1))
    assert "video2data.core.stages.register.sources.sample_sets" in modules
    for name in sorted(modules):
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            spec = None
        assert spec is not None, name
