"""分类后的入口应能从任意目录找到本仓库源码。"""
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPOSITORY = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("script", [
    "pipeline/run_stage.sh",
    "pipeline/run_batch.sh",
    "review/serve_results.sh",
    "feedback/run_feedback_screening.sh",
    "generation/run_r2v_quality.sh",
])
def test_shell_entrypoint_finds_runtime_from_another_directory(script, tmp_path):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PIPELINE_PYTHON"] = sys.executable
    arguments = ["prepare", "--help"] if script.endswith("run_r2v_quality.sh") else ["--help"]
    result = subprocess.run(
        ["bash", str(REPOSITORY / "pipelines" / "video2data" / "scripts" / script), *arguments],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


@pytest.mark.parametrize("script", [
    "feedback/feedback_batch_controller.py",
    "screening/local_screening_controller.py",
    "screening/model_experiment_controller.py",
    "generation/prepare_asset_variations.py",
    "generation/prepare_local_reference_pilot.py",
    "generation/prepare_game_art.py",
    "screening/prepare_pi3_demo.py",
    "validation/manual_stage_smoke.py",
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
