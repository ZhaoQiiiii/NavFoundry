"""Deterministic source-level split assignment."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from video2data.tasks.segmentation.source_splits import (
    SPLITS,
    assign_source_splits,
    split_for,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_assign_source_splits_is_available_from_source_splits():
    assert callable(assign_source_splits)
    assert SPLITS == ("train", "validation", "test")


def test_split_for_uses_eighty_ten_ten_thresholds():
    proportions = {"train": 80, "validation": 10, "test": 10}
    assert split_for(0, "g0", proportions) == "train"
    assert split_for(0, "g6", proportions) == "validation"
    assert split_for(0, "g9", proportions) == "test"


def test_source_splits_are_stable_unique_and_frozen():
    groups = [{"group_id": f"g{index}", "sample_ids": [f"s{index}"]}
              for index in range(10)]
    first = assign_source_splits(groups, seed=7)
    assert assign_source_splits(groups, seed=7) == first
    assert set(first["samples"]) == {f"s{index}" for index in range(10)}
    assert all(info["split"] in {"train", "validation", "test"}
               for info in first["groups"].values())
    assert first["normalization_scope"] == "train_only"
    assert first["schema_version"] == "source-splits-v1"
    frozen = {group_id: {"split": info["split"]}
              for group_id, info in first["groups"].items()}
    extended = groups + [{"group_id": "new", "sample_ids": ["s_new"]}]
    second = assign_source_splits(
        extended, seed=7, existing_splits={"groups": frozen})
    for group_id, info in first["groups"].items():
        assert second["groups"][group_id]["split"] == info["split"]


def test_single_video_allows_empty_splits_without_duplication():
    result = assign_source_splits([{"group_id": "only", "sample_ids": ["a"]}])
    assert sum(result["counts"].values()) == 1
    assert len(result["empty_splits"]) == 2
    assert set(result["empty_splits"]) <= {"train", "validation", "test"}


def test_duplicate_samples_or_sources_cannot_cross_groups():
    with pytest.raises(ValueError, match="duplicate_sample_in_source_groups"):
        assign_source_splits([{"group_id": "a", "sample_ids": ["same"]},
                              {"group_id": "b", "sample_ids": ["same"]}])
    with pytest.raises(ValueError, match="duplicate_source_group"):
        assign_source_splits([
            {"group_id": "a", "sample_ids": ["x"], "source_sha256": "f" * 64},
            {"group_id": "b", "sample_ids": ["y"], "source_sha256": "f" * 64}])


def test_dataset_export_uses_shared_version_without_video_curation():
    code = (
        "import sys\n"
        "from video2data.tasks.conversion import dataset_export\n"
        "assert dataset_export.VERSION == 'video-curation-1.3.0'\n"
        "assert 'video2data.video_curation' not in sys.modules\n"
    )
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "pipelines"))
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env,
                   check=True, capture_output=True, text=True)
