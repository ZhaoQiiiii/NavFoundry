"""Chunk planning + pose stitching for long-video vipe (pure numpy).

No torch/vipe imports — unit-testable under the pipeline venv (py3.12).

- ``plan_chunks``: split a sampled-frame sequence into overlapping windows
  whose boundaries land on ``clip_align`` multiples (so no fixed_clip segment
  straddles a chunk boundary).
- ``umeyama_align``: least-squares transform aligning one 3D point set to
  another (rigid SE3 by default; similarity Sim3 when ``with_scale=True``).
- ``stitch_chunks``: concatenate per-chunk c2w trajectories (each in its own
  SLAM world frame) into one global trajectory in the first chunk's frame,
  using the shared overlap frames to estimate each seam transform.
"""

import numpy as np


def plan_chunks(total_frames, chunk_size, overlap, clip_align):
    total = int(total_frames)
    ca = max(1, int(clip_align))
    if chunk_size is None or int(chunk_size) <= 0:
        return [(0, total)]
    cs = max(ca, (int(chunk_size) // ca) * ca)
    if total <= cs:
        return [(0, total)]
    ov = max(0, (int(overlap) // ca) * ca)
    ov = min(ov, (cs // (2 * ca)) * ca)  # keep stride >= overlap
    stride = cs - ov
    chunks = []
    start = 0
    while True:
        end = min(start + cs, total)
        chunks.append((start, end))
        if end >= total:
            break
        start += stride
    return chunks


def umeyama_align(src, dst, *, with_scale=False):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    assert src.shape == dst.shape and src.shape[1] == 3, "src/dst must be (M,3) and equal"
    m = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    cov = (dst_c.T @ src_c) / m
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_src = (src_c ** 2).sum() / m
        scale = float((D * np.diag(S)).sum() / var_src) if var_src > 0 else 1.0
    else:
        scale = 1.0
    t = mu_dst - scale * (R @ mu_src)
    T = np.eye(4)
    T[:3, :3] = (scale * R) if with_scale else R
    T[:3, 3] = t
    return T, scale


def stitch_chunks(chunk_extrinsics, overlap):
    chunks = [np.asarray(c, dtype=np.float64) for c in chunk_extrinsics]
    if len(chunks) == 1:
        return chunks[0]
    ov = int(overlap)
    global_chunks = [chunks[0]]                  # chunk 0 defines W_0
    for k in range(1, len(chunks)):
        prev_global = global_chunks[k - 1]
        cur = chunks[k]
        if ov > 0 and prev_global.shape[0] >= ov and cur.shape[0] >= ov:
            dst_centers = prev_global[-ov:, :3, 3]   # shared frames in W_0
            src_centers = cur[:ov, :3, 3]            # same frames in W_k
            G_k, _ = umeyama_align(src_centers, dst_centers, with_scale=False)
        else:
            G_k = np.eye(4)                          # no overlap -> plain append
        global_chunks.append(G_k @ cur)             # (4,4)@(n,4,4) -> (n,4,4)
    out = [global_chunks[0]]
    for k in range(1, len(global_chunks)):
        out.append(global_chunks[k][ov:] if ov > 0 else global_chunks[k])
    return np.concatenate(out, axis=0)


def assemble_chunks(chunk_extrinsics, chunk_intrinsics, overlap):
    global_extr = stitch_chunks(chunk_extrinsics, overlap)
    ov = int(overlap) if len(chunk_extrinsics) > 1 else 0
    intr_rows = []
    for k, (ex, itr) in enumerate(zip(chunk_extrinsics, chunk_intrinsics)):
        ex = np.asarray(ex)
        count = ex.shape[0] if k == 0 else max(0, ex.shape[0] - (ov if ov > 0 else 0))
        intr_rows.append(np.tile(np.asarray(itr, dtype=np.float64).reshape(1, 4), (count, 1)))
    global_intr = np.concatenate(intr_rows, axis=0)
    return global_extr, global_intr
