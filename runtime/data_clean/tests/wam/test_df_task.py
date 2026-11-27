"""Tests for DataFilterTask via synthetic episodes."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from wam_pipeline.tasks.acquisition.data_filter.task_data_filter import DataFilterTask

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _episode(dirpath: Path, n: int = 6) -> None:
    """v1.0 nested source with every dataset the agilex filter config declares.

    All zeros, which is in range for the joint/gripper bands (and the inf bands
    can never fail), so a fresh episode passes both check-a and check-b.
    """
    dirpath.mkdir(parents=True, exist_ok=True)
    with h5py.File(dirpath / "episode.hdf5", "w") as f:
        f.attrs["fps"] = 30
        f.attrs["valid_sample_count"] = n
        for side in ("left", "right"):
            arm = f"{side}_arm"
            grip = f"{side}_gripper"
            eef = f"{side}_eef"
            for grp in ("observations", "actions"):
                f.create_dataset(f"/{grp}/qpos/{arm}", data=np.zeros((n, 6), "float32"))
                f.create_dataset(f"/{grp}/gripper/{grip}", data=np.zeros((n, 1), "float32"))
                f.create_dataset(f"/{grp}/eef_pose/{eef}", data=np.zeros((n, 7), "float32"))
            # observation-only fields
            f.create_dataset(f"/observations/effort/{arm}", data=np.zeros((n, 6), "float32"))
            f.create_dataset(f"/observations/qvel/{arm}", data=np.zeros((n, 6), "float32"))


def _make_task(tmp_path: Path, out: Path, tol: float = 0.0) -> DataFilterTask:
    return DataFilterTask(
        input_path=str(tmp_path / "in.json"), output_path=str(out),
        ontology="agilex", data_range_tol=tol,
        runtime=dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False),
    )


def test_process_once_valid_delivery_json_minimal(tmp_path, monkeypatch):
    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode(ep_dir, n=6)
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    monkeypatch.setattr(task, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1",
            "episode_link": "tos://manifold-obs/ds/task/sess/episode_1",
            "id": 42, "device_name": "agilex",
            "tags": [{"category": "采检", "tag": "通过"}]}
    result = task.process_once(item)
    assert result is not None
    ep_out = out / "task" / "sess" / "episode_1"
    # no hdf5 produced by the filter
    assert not (ep_out / "episode.hdf5").exists()
    dj = json.loads((ep_out / "episode.json").read_text())
    assert dj["episode_id"] == "episode_1"
    assert dj["is_valid"] is True
    # filter delivery carries only episode_id + is_valid (+ nothing else)
    assert "episode_file" not in dj and "episode_info" not in dj
    for k in ("episode_link", "tags", "id", "device_name"):
        assert k not in dj
    info = json.loads((out / "log" / "info" / "episode_1.json").read_text())
    assert info["acquisition_info"]["data_filter"]["is_valid"] is True


def test_process_once_missing_episode(tmp_path, monkeypatch):
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    missing = tmp_path / "manifold-obs" / "ds" / "gone"
    monkeypatch.setattr(task, "_episode_dir", lambda item: missing)
    item = {"episode_id": "gone", "episode_link": "tos://manifold-obs/ds/task/sess/gone",
            "tags": [{"category": "采检", "tag": "通过"}]}
    assert task.process_once(item) is None
    info = json.loads((out / "log" / "info" / "gone.json").read_text())
    section = info["acquisition_info"]["data_filter"]
    assert section["is_valid"] is False
    assert "missing episode.hdf5" in section["invalid_reason"]
    dj = json.loads((out / "task" / "sess" / "gone" / "episode.json").read_text())
    assert dj["is_valid"] is False


def test_process_once_out_of_range(tmp_path, monkeypatch):
    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode(ep_dir, n=6)
    with h5py.File(ep_dir / "episode.hdf5", "a") as f:
        arr = f["/observations/qpos/left_arm"][:]
        arr[3, 0] = 99.0  # way beyond deg(154)
        f["/observations/qpos/left_arm"][...] = arr
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    monkeypatch.setattr(task, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1",
            "episode_link": "tos://manifold-obs/ds/task/sess/episode_1",
            "tags": [{"category": "采检", "tag": "通过"}]}
    assert task.process_once(item) is None
    ep_out = out / "task" / "sess" / "episode_1"
    assert not (ep_out / "episode.hdf5").exists()  # filter never writes hdf5
    info = json.loads((out / "log" / "info" / "episode_1.json").read_text())
    section = info["acquisition_info"]["data_filter"]
    assert section["is_valid"] is False
    assert "out of range" in section["invalid_reason"]
    dj = json.loads((ep_out / "episode.json").read_text())
    assert dj["is_valid"] is False


def test_tol_ratio_expands_range(tmp_path, monkeypatch):
    # a value just past the gripper max (0.1) passes once tol widens the band
    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode(ep_dir, n=6)
    with h5py.File(ep_dir / "episode.hdf5", "a") as f:
        arr = f["/observations/gripper/left_gripper"][:]
        arr[0, 0] = 0.14  # gripper max=0.1, min=0 -> span 0.1; tol=0.5 -> hi=0.15
        f["/observations/gripper/left_gripper"][...] = arr
    out = tmp_path / "out"
    # strict: out of range
    strict = _make_task(tmp_path, out, tol=0.0)
    monkeypatch.setattr(strict, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1",
            "episode_link": "tos://manifold-obs/ds/task/sess/episode_1",
            "tags": [{"category": "采検", "tag": "通过"}]}
    assert strict.process_once(item) is None
    # with tol=0.5 the band expands to [-0.05, 0.15] -> 0.14 passes
    out2 = tmp_path / "out2"
    lenient = _make_task(tmp_path, out2, tol=0.5)
    monkeypatch.setattr(lenient, "_episode_dir", lambda item: ep_dir)
    assert lenient.process_once(item) is not None


def test_unknown_ontology_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown ontology"):
        DataFilterTask(
            input_path=str(tmp_path / "in.json"), output_path=str(tmp_path / "out"),
            ontology="does_not_exist",
            runtime=dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False),
        )


def test_missing_ontology_raises(tmp_path):
    with pytest.raises(ValueError, match="requires 'ontology'"):
        DataFilterTask(
            input_path=str(tmp_path / "in.json"), output_path=str(tmp_path / "out"),
            runtime=dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False),
        )


def test_negative_tol_raises(tmp_path):
    with pytest.raises(ValueError, match="data_range_tol"):
        DataFilterTask(
            input_path=str(tmp_path / "in.json"), output_path=str(tmp_path / "out"),
            ontology="agilex", data_range_tol=-0.1,
            runtime=dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False),
        )


def test_filter_then_convert_gate(tmp_path, monkeypatch):
    """An episode the filter marks invalid is skipped by convert's DataLoader."""
    from wam_pipeline.common.data_io.data_loader import DataLoader

    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode(ep_dir, n=6)
    with h5py.File(ep_dir / "episode.hdf5", "a") as f:
        arr = f["/observations/qpos/left_arm"][:]; arr[0, 0] = 99.0
        f["/observations/qpos/left_arm"][...] = arr
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    monkeypatch.setattr(task, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1",
            "episode_link": "tos://manifold-obs/ds/task/sess/episode_1",
            "tags": [{"category": "采检", "tag": "通过"}]}
    # filter marks it invalid
    assert task.process_once(item) is None

    # convert's DataLoader over the same source should skip it (delivery is_valid=False)
    src = tmp_path / "in.json"
    src.write_text(json.dumps([item]))
    loader = DataLoader([src], output_path=out, task_name="format_convert",
                        info_section="acquisition_info", overwrite=False)
    assert loader.fetch_all() == []  # gated out by Rule 1 (upstream is_valid=False)


def _episode_v1(dirpath: Path, n: int = 6, right_arm_w: int = 6) -> None:
    """Same v1.0 source as :func:`_episode`, but with the action-side right arm
    width overridable so check-b can be driven to a mismatch (obs stays 6)."""
    _episode(dirpath, n=n)
    if right_arm_w == 6:
        return
    with h5py.File(dirpath / "episode.hdf5", "a") as f:
        del f["/actions/qpos/right_arm"]
        f.create_dataset("/actions/qpos/right_arm",
                         data=np.zeros((n, right_arm_w), "float32"))


def test_process_once_dim_mismatch_invalid(tmp_path, monkeypatch):
    # check-b fails: action right_arm width 7 != obs 6. Widening (not narrowing)
    # keeps check-a valid — it only reads the 6 columns its config declares — so
    # this exercises check-b specifically rather than tripping check-a first.
    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode_v1(ep_dir, n=6, right_arm_w=7)
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    monkeypatch.setattr(task, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1",
            "episode_link": "tos://manifold-obs/ds/task/sess/episode_1",
            "tags": [{"category": "采检", "tag": "通过"}]}
    assert task.process_once(item) is None
    info = json.loads((out / "log" / "info" / "episode_1.json").read_text())
    section = info["acquisition_info"]["data_filter"]
    assert section["is_valid"] is False
    assert "dim mismatch" in section["invalid_reason"]


def test_process_once_dim_match_valid(tmp_path, monkeypatch):
    # both check-a and check-b pass (action/obs widths agree at 6)
    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode_v1(ep_dir, n=6, right_arm_w=6)
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    monkeypatch.setattr(task, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1",
            "episode_link": "tos://manifold-obs/ds/task/sess/episode_1",
            "tags": [{"category": "采检", "tag": "通过"}]}
    assert task.process_once(item) is not None
    info = json.loads((out / "log" / "info" / "episode_1.json").read_text())
    assert info["acquisition_info"]["data_filter"]["is_valid"] is True
