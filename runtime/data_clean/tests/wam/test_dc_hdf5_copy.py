"""Tests for the generic hdf5_copy convert engine (v1.0 whole-tree copy)."""

import base64
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np

from wam_pipeline.tasks.acquisition.data_convert.utils import hdf5_copy

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _make_source(dirpath: Path, n: int, cams, cam_frames: int,
                 with_dimnames: bool = True) -> Path:
    """Write a v1.0 source episode: root attrs, nested obs/actions, /metadata."""
    dirpath.mkdir(parents=True, exist_ok=True)
    src = dirpath / "episode.hdf5"
    with h5py.File(src, "w") as f:
        f.attrs["fps"] = 30
        f.attrs["duration"] = n / 30.0
        f.attrs["valid_sample_count"] = n
        f.create_dataset("/observations/qpos/left_arm", data=np.arange(n * 7).reshape(n, 7).astype("float32"))
        f.create_dataset("/actions/qpos/left_arm", data=np.zeros((n, 7), "float32"))
        # metadata: cameras + dim_names
        for cam, (w, h) in cams.items():
            g = f.create_group(f"/metadata/cameras/{cam}")
            g.attrs["file"] = f"{cam}.mp4"
            g.attrs["width"] = w
            g.attrs["height"] = h
            g.attrs["frame_count"] = n
        if with_dimnames:
            names = ["j0", "j1", "j2", "j3", "j4", "j5", "j6"]
            og = f.create_group("/metadata/observations/qpos/left_arm")
            og.attrs["dim_names_json"] = json.dumps(names)
    # write mp4s
    for cam, (w, h) in cams.items():
        vw = cv2.VideoWriter(str(dirpath / f"{cam}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
        for i in range(cam_frames):
            vw.write(np.full((h, w, 3), i % 256, dtype=np.uint8))
        vw.release()
    return src


def test_convert_copies_lowdim_tree(tmp_path):
    ep = tmp_path / "ep"
    src = _make_source(ep, n=6, cams={"cam_head": (8, 6)}, cam_frames=6)
    out = tmp_path / "out.hdf5"
    hdf5_copy.convert(str(src), str(ep), str(out))
    with h5py.File(out, "r") as f:
        # low-dim leaves copied verbatim (path + shape preserved)
        assert f["observations/qpos/left_arm"].shape == (6, 7)
        assert f["actions/qpos/left_arm"].shape == (6, 7)
        # values preserved
        assert np.array_equal(
            f["observations/qpos/left_arm"][:], np.arange(6 * 7).reshape(6, 7))
        # /metadata is NOT copied into the delivery hdf5
        assert "metadata" not in f


def test_convert_adds_camera_images(tmp_path):
    ep = tmp_path / "ep"
    src = _make_source(ep, n=6, cams={"cam_head": (8, 6)}, cam_frames=6)
    out = tmp_path / "out.hdf5"
    hdf5_copy.convert(str(src), str(ep), str(out))
    with h5py.File(out, "r") as f:
        ds = f["observations/camera/cam_head"]
        assert ds.shape == (6,)
        raw = base64.b64decode(ds[0])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (6, 8, 3)


def test_convert_returns_frame_count(tmp_path):
    # convert returns only N; no episode_info is assembled (meta stays in source)
    ep = tmp_path / "ep"
    src = _make_source(ep, n=6, cams={"cam_head": (8, 6)}, cam_frames=6)
    out = tmp_path / "out.hdf5"
    n = hdf5_copy.convert(str(src), str(ep), str(out))
    assert n == 6
    assert isinstance(n, int)


def test_variable_camera_count(tmp_path):
    # 3 cams vs 4 cams both work purely from /metadata/cameras
    ep = tmp_path / "ep"
    cams = {"cam_head": (8, 6), "cam_wrist_left": (8, 6),
            "cam_wrist_right": (8, 6), "cam_chest": (8, 6)}
    src = _make_source(ep, n=6, cams=cams, cam_frames=6)
    out = tmp_path / "out.hdf5"
    hdf5_copy.convert(str(src), str(ep), str(out))
    with h5py.File(out, "r") as f:
        for cam in cams:
            assert f[f"observations/camera/{cam}"].shape == (6,)


def test_camera_frame_tolerance_and_trim(tmp_path):
    # cam has N+1 frames; within max_extra_frames=1 -> trimmed to N
    ep = tmp_path / "ep"
    src = _make_source(ep, n=6, cams={"cam_head": (8, 6)}, cam_frames=7)
    out = tmp_path / "out.hdf5"
    hdf5_copy.convert(str(src), str(ep), str(out), max_extra_frames=1)
    with h5py.File(out, "r") as f:
        assert f["observations/camera/cam_head"].shape == (6,)


def test_camera_too_many_frames_raises(tmp_path):
    ep = tmp_path / "ep"
    src = _make_source(ep, n=6, cams={"cam_head": (8, 6)}, cam_frames=9)
    out = tmp_path / "out.hdf5"
    import pytest
    with pytest.raises(RuntimeError):
        hdf5_copy.convert(str(src), str(ep), str(out), max_extra_frames=1)


def test_missing_camera_mp4_raises(tmp_path):
    ep = tmp_path / "ep"
    src = _make_source(ep, n=6, cams={"cam_head": (8, 6)}, cam_frames=6)
    (ep / "cam_head.mp4").unlink()  # declared but file gone
    out = tmp_path / "out.hdf5"
    import pytest
    with pytest.raises(RuntimeError):
        hdf5_copy.convert(str(src), str(ep), str(out))


def test_no_cameras_group_ok(tmp_path):
    ep = tmp_path / "ep"
    src = _make_source(ep, n=6, cams={}, cam_frames=0)
    out = tmp_path / "out.hdf5"
    n = hdf5_copy.convert(str(src), str(ep), str(out))
    assert n == 6
    with h5py.File(out, "r") as f:
        assert f["observations/qpos/left_arm"].shape == (6, 7)
        assert "camera" not in f["observations"]


def test_convert_truncates_lowdim_to_n(tmp_path):
    """Test that convert truncates low-dim datasets to valid_sample_count (N)."""
    ep = tmp_path / "ep"
    ep.mkdir(parents=True, exist_ok=True)
    src = ep / "episode.hdf5"

    # Write source with 10 low-dim frames but valid_sample_count=6
    n = 6
    with h5py.File(src, "w") as f:
        f.attrs["fps"] = 30
        f.attrs["duration"] = n / 30.0
        f.attrs["valid_sample_count"] = n
        # Create dataset with 10 rows seeded with np.arange so we can verify first 6 are kept
        f.create_dataset("/observations/qpos/left_arm", data=np.arange(10 * 7).reshape(10, 7).astype("float32"))
        f.create_dataset("/actions/qpos/left_arm", data=np.zeros((10, 7), "float32"))
        # metadata: camera with 6 frames (matching valid_sample_count)
        g = f.create_group("/metadata/cameras/cam_head")
        g.attrs["file"] = "cam_head.mp4"
        g.attrs["width"] = 8
        g.attrs["height"] = 6
        g.attrs["frame_count"] = n
        names = ["j0", "j1", "j2", "j3", "j4", "j5", "j6"]
        og = f.create_group("/metadata/observations/qpos/left_arm")
        og.attrs["dim_names_json"] = json.dumps(names)

    # Write mp4 with 6 frames
    vw = cv2.VideoWriter(str(ep / "cam_head.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), 10, (8, 6))
    for i in range(n):
        vw.write(np.full((6, 8, 3), i % 256, dtype=np.uint8))
    vw.release()

    out = tmp_path / "out.hdf5"
    hdf5_copy.convert(str(src), str(ep), str(out))

    # Verify truncation: output should have 6 rows, not 10
    with h5py.File(out, "r") as f:
        obs_data = f["observations/qpos/left_arm"][:]
        assert obs_data.shape == (6, 7), f"Expected shape (6, 7), got {obs_data.shape}"
        # Verify the first 6 rows are preserved (seeded with np.arange(10*7))
        expected = np.arange(6 * 7).reshape(6, 7).astype("float32")
        assert np.array_equal(obs_data, expected), "Output rows should be the first 6 rows"
        # Also verify actions were truncated
        assert f["actions/qpos/left_arm"].shape == (6, 7)
