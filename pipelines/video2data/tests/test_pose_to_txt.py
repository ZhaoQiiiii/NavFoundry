"""Tests for the 19-dim CameraCtrl txt conversion (pure numpy, no torch/vipe)."""

from pathlib import Path

import numpy as np

from video2data.video_curation.pose_to_txt import (
    c2w_to_w2c,
    write_19d_txt,
)


def camera_lines_to_pose_array(camera_lines):
    return np.asarray([[float(value) for value in line.strip().split()] for line in camera_lines])


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_c2w_to_w2c_is_true_inverse():
    # Build a known c2w with rotation R and camera position t.
    R = _rot_z(0.3)
    t = np.array([1.0, -2.0, 3.0])
    c2w = np.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = t
    w2c = c2w_to_w2c(c2w[None])  # (1,4,4) -> (1,3,4)

    assert w2c.shape == (1, 3, 4)
    # R_w2c = R^T
    np.testing.assert_allclose(w2c[0, :3, :3], R.T, atol=1e-6)
    # t_w2c = -R^T t
    np.testing.assert_allclose(w2c[0, :3, 3], -R.T @ t, atol=1e-6)
    # Composing c2w then w2c maps the camera origin to 0.
    full_w2c = np.eye(4)
    full_w2c[:3, :] = w2c[0]
    np.testing.assert_allclose((full_w2c @ c2w)[:3], np.eye(4)[:3], atol=1e-6)


def test_write_19d_txt_format_and_roundtrip(tmp_path: Path):
    N = 3
    extr = np.stack([np.eye(4) for _ in range(N)])  # identity c2w
    # fx,fy,cx,cy in pixels for a 640x480 frame
    intr = np.tile(np.array([320.0, 320.0, 320.0, 240.0]), (N, 1))
    out = tmp_path / "v.txt"

    n = write_19d_txt(extr, intr, width=640.0, height=480.0, out_path=out)
    assert n == N

    lines = out.read_text(encoding="utf-8").splitlines()
    # First line is blank (CameraCtrl convention), then N rows.
    assert lines[0] == ""
    rows = [ln for ln in lines if ln.strip()]
    assert len(rows) == N
    # Each row has 19 whitespace-separated values.
    assert all(len(r.split()) == 19 for r in rows)

    # Downstream parser accepts it (its only hard requirement is 19 values/line).
    arr = camera_lines_to_pose_array(rows)
    assert arr.shape == (N, 19)
    # Intrinsics normalized: fx/W, fy/H, cx/W, cy/H.
    np.testing.assert_allclose(arr[0, 1], 320.0 / 640.0, atol=1e-6)  # fx/W
    np.testing.assert_allclose(arr[0, 2], 320.0 / 480.0, atol=1e-6)  # fy/H
    np.testing.assert_allclose(arr[0, 3], 320.0 / 640.0, atol=1e-6)  # cx/W
    np.testing.assert_allclose(arr[0, 4], 240.0 / 480.0, atol=1e-6)  # cy/H
    # frame index column counts 0..N-1
    assert [int(arr[i, 0]) for i in range(N)] == [0, 1, 2]
    # k1,k2 are zero
    np.testing.assert_allclose(arr[:, 5:7], 0.0, atol=1e-12)
    # identity c2w -> identity w2c 3x4 in cols 7..18
    np.testing.assert_allclose(arr[0, 7:19], np.eye(4)[:3].reshape(-1), atol=1e-6)
