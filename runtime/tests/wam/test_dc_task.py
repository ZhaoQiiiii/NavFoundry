"""Tests for FormatConvertTask via synthetic v1.0 episodes."""

import base64
import json
import os
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np

from wam_pipeline.tasks.acquisition.data_convert.task_format_convert import FormatConvertTask

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _episode(dirpath: Path, n: int = 6, cam_frames: int = 6,
             cams=("cam_head", "cam_wrist_left", "cam_wrist_right")) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    with h5py.File(dirpath / "episode.hdf5", "w") as f:
        f.attrs["fps"] = 30
        f.attrs["duration"] = n / 30.0
        f.attrs["valid_sample_count"] = n
        f.create_dataset("/observations/qpos/left_arm", data=np.zeros((n, 7), "float32"))
        f.create_dataset("/actions/qpos/left_arm", data=np.zeros((n, 7), "float32"))
        og = f.create_group("/metadata/observations/qpos/left_arm")
        og.attrs["dim_names_json"] = json.dumps(["j0","j1","j2","j3","j4","j5","j6"])
        for cam in cams:
            g = f.create_group(f"/metadata/cameras/{cam}")
            g.attrs["file"] = f"{cam}.mp4"
            g.attrs["width"] = 8
            g.attrs["height"] = 6
            g.attrs["frame_count"] = n
    for cam in cams:
        vw = cv2.VideoWriter(str(dirpath / f"{cam}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 10, (8, 6))
        for i in range(cam_frames):
            vw.write(np.full((6, 8, 3), i % 256, dtype=np.uint8))
        vw.release()


def _make_task(tmp_path: Path, out: Path) -> FormatConvertTask:
    return FormatConvertTask(
        input_path=str(tmp_path / "in.json"), output_path=str(out),
        runtime=dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False),
    )


def test_process_once_success(tmp_path, monkeypatch):
    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode(ep_dir, n=6, cam_frames=6)
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    monkeypatch.setattr(task, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1", "episode_link": "tos://manifold-obs/ds/task/sess/episode_1",
            "id": 111854, "device_name": "ti5", "collector_id": "chenruifu", "tags": [{"category": "采检", "tag": "通过"}]}
    result = task.process_once(item)
    assert result is not None
    ep_out = out / "task" / "sess" / "episode_1"
    h5 = ep_out / "episode.hdf5"
    assert h5.exists()
    with h5py.File(h5, "r") as f:
        # low-dim tree copied verbatim
        assert f["observations/qpos/left_arm"].shape == (6, 7)
        assert f["actions/qpos/left_arm"].shape == (6, 7)
        # camera images at observations/camera/<cam>
        assert f["observations/camera/cam_head"].shape == (6,)
        # /metadata not copied
        assert "metadata" not in f
    dj = json.loads((ep_out / "episode.json").read_text())
    assert dj["episode_file"] == str(h5)
    assert dj["episode_id"] == "episode_1"
    # no episode_info in the delivery: all meta already lives in the source hdf5
    assert "episode_info" not in dj
    for k in ("episode_link", "tags", "id", "device_name", "collector_id"):
        assert k not in dj
    info = json.loads((out / "log" / "info" / "episode_1.json").read_text())
    section = info["acquisition_info"]["format_convert"]
    assert section["is_valid"] is True
    assert section["frames"] == 6  # frame count still recorded in bookkeeping


def test_variable_camera_count(tmp_path, monkeypatch):
    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode(ep_dir, n=6, cam_frames=6,
             cams=("cam_head", "cam_wrist_left", "cam_wrist_right", "cam_chest"))
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    monkeypatch.setattr(task, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1", "episode_link": "tos://manifold-obs/ds/task/sess/episode_1",
            "tags": [{"category": "采检", "tag": "通过"}]}
    assert task.process_once(item) is not None
    with h5py.File(out / "task" / "sess" / "episode_1" / "episode.hdf5", "r") as f:
        assert f["observations/camera/cam_chest"].shape == (6,)


def test_process_once_missing_episode(tmp_path, monkeypatch):
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    missing = tmp_path / "manifold-obs" / "ds" / "gone"
    monkeypatch.setattr(task, "_episode_dir", lambda item: missing)
    item = {"episode_id": "gone", "episode_link": "tos://manifold-obs/ds/gone",
            "tags": [{"category": "采检", "tag": "通过"}]}
    assert task.process_once(item) is None
    info = json.loads((out / "log" / "info" / "gone.json").read_text())
    assert info["acquisition_info"]["format_convert"]["is_valid"] is False


def test_process_once_engine_exception(tmp_path, monkeypatch):
    ep_dir = tmp_path / "manifold-obs" / "ds" / "episode_1"
    _episode(ep_dir, n=6, cam_frames=6)
    out = tmp_path / "out"
    task = _make_task(tmp_path, out)
    monkeypatch.setattr(task, "_episode_dir", lambda item: ep_dir)
    item = {"episode_id": "episode_1", "episode_link": "tos://manifold-obs/ds/episode_1",
            "tags": [{"category": "采检", "tag": "通过"}]}
    with patch("wam_pipeline.tasks.acquisition.data_convert.task_format_convert.hdf5_copy") as mock_mod:
        mock_mod.convert.side_effect = RuntimeError("boom")
        assert task.process_once(item) is None
    info = json.loads((out / "log" / "info" / "episode_1.json").read_text())
    section = info["acquisition_info"]["format_convert"]
    assert section["is_valid"] is False
    assert "boom" in section["invalid_reason"]


def test_episode_dir_resolves_under_root(tmp_path):
    task = _make_task(tmp_path, tmp_path / "out")
    ep = task._episode_dir({"episode_link": "tos://manifold-obs/collect_data/x/episode_5"})
    assert str(ep) == "/manifold-obs/collect_data/x/episode_5"
