"""Tests for chunk planning + pose stitching (pure numpy, no torch/vipe)."""

import numpy as np

from wm_pipeline.tasks.annotation.camera_pose.utils.pose_align import (
    assemble_chunks,
    plan_chunks,
    stitch_chunks,
    umeyama_align,
)


def test_plan_chunks_disabled_returns_single():
    assert plan_chunks(1000, 0, 81, 81) == [(0, 1000)]
    assert plan_chunks(1000, -1, 81, 81) == [(0, 1000)]


def test_plan_chunks_total_smaller_than_chunk_single():
    assert plan_chunks(100, 1620, 81, 81) == [(0, 100)]


def test_plan_chunks_overlap_and_alignment():
    chunks = plan_chunks(300, 162, 81, 81)
    assert chunks == [(0, 162), (81, 243), (162, 300)]
    # every start is a multiple of clip_align
    assert all(s % 81 == 0 for s, _ in chunks)
    # non-last ends are multiples of clip_align
    assert all(e % 81 == 0 for _, e in chunks[:-1])
    # consecutive chunks share exactly `overlap` frames
    assert chunks[0][1] - chunks[1][0] == 81
    assert chunks[1][1] - chunks[2][0] == 81
    # full coverage, last ends at total
    assert chunks[0][0] == 0 and chunks[-1][1] == 300


def test_plan_chunks_snaps_down_to_clip_align():
    # chunk_size 200 -> floor to 162 (2*81); overlap 100 -> floor to 81
    chunks = plan_chunks(500, 200, 100, 81)
    assert chunks[0] == (0, 162)
    assert chunks[0][1] - chunks[1][0] == 81  # overlap snapped to 81


def test_umeyama_recovers_rigid_transform():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(20, 3))
    theta = np.pi / 3
    R = np.array([[np.cos(theta), -np.sin(theta), 0],
                  [np.sin(theta),  np.cos(theta), 0],
                  [0, 0, 1]])
    t = np.array([1.0, -2.0, 0.5])
    dst = (R @ src.T).T + t
    T, scale = umeyama_align(src, dst, with_scale=False)
    assert abs(scale - 1.0) < 1e-9
    src_h = np.c_[src, np.ones(len(src))]
    mapped = (T @ src_h.T).T[:, :3]
    assert np.allclose(mapped, dst, atol=1e-8)


def test_umeyama_recovers_scale():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(30, 3))
    theta = 0.7
    R = np.array([[np.cos(theta), -np.sin(theta), 0],
                  [np.sin(theta),  np.cos(theta), 0],
                  [0, 0, 1]])
    s = 2.5
    t = np.array([3.0, 1.0, -1.0])
    dst = s * (R @ src.T).T + t
    T, scale = umeyama_align(src, dst, with_scale=True)
    assert abs(scale - s) < 1e-6
    src_h = np.c_[src, np.ones(len(src))]
    mapped = (T @ src_h.T).T[:, :3]
    assert np.allclose(mapped, dst, atol=1e-6)


def _curved_traj(n, offset=0):
    """c2w poses (identity rotation) with a non-collinear helix camera center."""
    poses = np.stack([np.eye(4) for _ in range(n)])
    for i in range(n):
        k = i + offset
        poses[i, :3, 3] = [np.sin(0.3 * k), 0.2 * k, np.cos(0.3 * k)]
    return poses


def test_stitch_single_chunk_returns_as_is():
    p = _curved_traj(5)
    out = stitch_chunks([p], overlap=0)
    assert np.allclose(out, p)


def test_stitch_two_chunks_recovers_global():
    glob = _curved_traj(10)
    overlap = 3
    c0 = glob[0:6].copy()
    theta = 0.5
    R = np.array([[np.cos(theta), -np.sin(theta), 0],
                  [np.sin(theta),  np.cos(theta), 0],
                  [0, 0, 1]])
    G = np.eye(4); G[:3, :3] = R; G[:3, 3] = [5.0, -2.0, 1.0]
    c1 = np.linalg.inv(G) @ glob[3:10]          # (7,4,4) in an independent frame
    out = stitch_chunks([c0, c1], overlap=overlap)
    assert out.shape[0] == 10                    # 6 + (7-3), frame count conserved
    assert np.allclose(out[:, :3, 3], glob[:, :3, 3], atol=1e-8)


def test_assemble_chunks_intrinsics_length_matches():
    c0 = _curved_traj(6)
    c1 = _curved_traj(7, offset=3)
    i0 = np.array([320.0, 320.0, 320.0, 240.0])
    i1 = np.array([300.0, 300.0, 310.0, 230.0])
    extr, intr = assemble_chunks([c0, c1], [i0, i1], overlap=3)
    assert extr.shape[0] == intr.shape[0] == 10
    assert np.allclose(intr[0], i0)
    assert np.allclose(intr[-1], i1)
