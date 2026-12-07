"""分类后的入口应能从任意目录找到本仓库源码。"""
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPOSITORY = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("script", [
    "video2data/pipeline/run_stage.sh",
    "video2data/pipeline/run_batch.sh",
    "video2data/review/serve_results.sh",
    "video2data/feedback/run_feedback_screening.sh",
    "video2data/generation/run_r2v_quality.sh",
])
def test_shell_entrypoint_finds_runtime_from_another_directory(script, tmp_path):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PIPELINE_PYTHON"] = sys.executable
    arguments = ["prepare", "--help"] if script.endswith("run_r2v_quality.sh") else ["--help"]
    result = subprocess.run(
        ["bash", str(REPOSITORY / "scripts" / script), *arguments],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


@pytest.mark.parametrize("script", [
    "video2data/feedback/feedback_batch_controller.py",
    "video2data/screening/local_screening_controller.py",
    "video2data/screening/model_experiment_controller.py",
    "video2data/generation/prepare_asset_variations.py",
    "video2data/generation/prepare_local_reference_pilot.py",
    "video2data/generation/prepare_game_art.py",
    "video2data/screening/prepare_pi3_demo.py",
    "video2data/validation/manual_stage_smoke.py",
])
def test_python_entrypoint_finds_runtime_from_another_directory(script, tmp_path):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(REPOSITORY / "scripts" / script), "--help"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
