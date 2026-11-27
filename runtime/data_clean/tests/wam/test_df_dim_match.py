"""Tests for check-b: action vs observation same-name dim match (shape[1:])."""

import os
from pathlib import Path

import h5py
import numpy as np

from wam_pipeline.tasks.acquisition.data_filter.utils.dim_match import (
    check_action_obs_dims,
)

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _write(path: Path, actions: dict, observations: dict) -> None:
    """Write a v1.0-ish source hdf5 with given {relpath: (shape,)} leaf specs."""
    with h5py.File(path, "w") as f:
        for rel, shape in actions.items():
            f.create_dataset(f"/actions/{rel}", data=np.zeros(shape, "float32"))
        for rel, shape in observations.items():
            f.create_dataset(f"/observations/{rel}", data=np.zeros(shape, "float32"))


def test_matching_widths_pass(tmp_path):
    p = tmp_path / "e.hdf5"
    _write(p, {"qpos/left_arm": (6, 7), "qpos/right_arm": (6, 7)},
              {"qpos/left_arm": (6, 7), "qpos/right_arm": (6, 7)})
    ok, reason = check_action_obs_dims(str(p))
    assert ok is True
    assert reason == ""


def test_mismatched_width_fails(tmp_path):
    p = tmp_path / "e.hdf5"
    _write(p, {"qpos/left_arm": (6, 6)}, {"qpos/left_arm": (6, 7)})
    ok, reason = check_action_obs_dims(str(p))
    assert ok is False
    assert "qpos/left_arm" in reason
    assert "(6, 6)" in reason and "(6, 7)" in reason


def test_observation_missing_subpath_skipped(tmp_path):
    # action has waist but observation does not -> that pair is skipped, others pass
    p = tmp_path / "e.hdf5"
    _write(p, {"qpos/waist": (6, 2), "qpos/left_arm": (6, 7)},
              {"qpos/left_arm": (6, 7)})
    ok, reason = check_action_obs_dims(str(p))
    assert ok is True
    assert reason == ""


def test_mixed_skip_and_match(tmp_path):
    # left_arm matches, right_arm mismatches, head skipped (no obs) -> fail on right_arm
    p = tmp_path / "e.hdf5"
    _write(p, {"qpos/left_arm": (6, 7), "qpos/right_arm": (6, 6), "qpos/head": (6, 3)},
              {"qpos/left_arm": (6, 7), "qpos/right_arm": (6, 7)})
    ok, reason = check_action_obs_dims(str(p))
    assert ok is False
    assert "qpos/right_arm" in reason


def test_1d_leaf_matches(tmp_path):
    # (N,) leaves: shape[1:] is () on both sides -> equal -> pass
    p = tmp_path / "e.hdf5"
    _write(p, {"flag": (6,)}, {"flag": (6,)})
    ok, reason = check_action_obs_dims(str(p))
    assert ok is True
    assert reason == ""


def test_no_actions_group_passes(tmp_path):
    p = tmp_path / "e.hdf5"
    _write(p, {}, {"qpos/left_arm": (6, 7)})
    ok, reason = check_action_obs_dims(str(p))
    assert ok is True
    assert reason == ""
