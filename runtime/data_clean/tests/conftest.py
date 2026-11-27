"""pytest fixtures and shared test utilities for wm_pipeline tests.

Provides:
  Fixtures — tmp_output_path, sample_items, workflow_config
"""

import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from tests.mocks import MockData


# ═════════════════════════════════════════════════════════════════════════════
# Shared Fixtures
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def tmp_output_path() -> Path:
    """Temporary output directory, cleaned up after test."""
    tmp_dir = tempfile.mkdtemp()
    yield Path(tmp_dir)
    shutil.rmtree(tmp_dir)


@pytest.fixture
def sample_items() -> list[dict[str, Any]]:
    """10 standard test items."""
    return MockData.items(10)


@pytest.fixture
def workflow_config() -> dict[str, Any]:
    """Basic 3-task workflow config."""
    return MockData.workflow_config(tasks={
        "acquisition": {"num_workers": 1, "device": "cpu"},
        "quality_check": {"num_workers": 1, "device": "cpu"},
        "features": {"num_workers": 1, "device": "cpu"},
    })


@pytest.fixture
def mock_data_file(tmp_path: Path) -> Path:
    """Pre-populated JSON file with MockData.items(10)."""
    data = MockData.items(10)
    path = tmp_path / "input.json"
    MockData.write(data, path)
    return path
