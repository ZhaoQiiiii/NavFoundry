"""Convert vipe camera poses to 19-dim CameraCtrl/RealEstate10K txt.

Pure numpy — no torch/vipe — so it is unit-testable under the pipeline venv.
Ported from the 1.0 ``pose_hdf5_to_txt.py`` math.

vipe and RE10K share the OpenCV/COLMAP convention (+X right, +Y down, +Z
forward, right-handed). vipe yields camera-to-world (c2w); the 19-dim format
needs world-to-camera (w2c). So we only invert c2w -> w2c — no axis flips.

The 19 columns per frame are:
    [frame_idx, fx/W, fy/H, cx/W, cy/H, k1=0, k2=0, *w2c_3x4_flattened(12)]
The file begins with one blank line (CameraCtrl convention).
"""

from pathlib import Path

import numpy as np


def c2w_to_w2c(extrinsic: np.ndarray) -> np.ndarray:
    """Invert camera-to-world 4x4 matrices to world-to-camera 3x4.

    Args:
        extrinsic: ``(N,4,4)`` (or ``(N,3,4)`` / ``(N,12)``) cam2world matrices.

    Returns:
        ``(N,3,4)`` world-to-camera matrices: ``R_w2c = R_c2w^T`` and
        ``t_w2c = -R_c2w^T @ t_c2w``.
    """
    arr = np.asarray(extrinsic, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 12:
        arr = arr.reshape(-1, 3, 4)
    elif arr.shape[1:] == (4, 4):
        arr = arr[:, :3, :]
    elif arr.shape[1:] == (3, 4):
        pass
    else:
        raise ValueError(f"Unsupported extrinsic shape: {arr.shape}")

    R = arr[:, :3, :3]            # (N,3,3) c2w rotation
    t = arr[:, :3, 3]             # (N,3)   camera position in world
    R_T = R.transpose(0, 2, 1)    # (N,3,3) w2c rotation
    t_w2c = -(R_T @ t[..., None]).squeeze(-1)  # (N,3)

    w2c = np.zeros((arr.shape[0], 3, 4), dtype=np.float64)
    w2c[:, :3, :3] = R_T
    w2c[:, :3, 3] = t_w2c
    return w2c


def write_19d_txt(
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    width: float,
    height: float,
    out_path: Path,
) -> int:
    """Write 19-dim CameraCtrl txt for one video. Returns the frame count.

    Args:
        extrinsic: ``(N,4,4)`` cam2world matrices from vipe.
        intrinsic: ``(N,4)`` ``[fx, fy, cx, cy]`` in pixels.
        width:  frame width in pixels (for intrinsics normalization).
        height: frame height in pixels.
        out_path: destination txt path (parent dirs created).
    """
    extrinsic = np.asarray(extrinsic, dtype=np.float64)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    if extrinsic.shape[0] != intrinsic.shape[0]:
        raise ValueError("pose_intrinsics_count_mismatch")
    n = extrinsic.shape[0]
    if n == 0:
        raise ValueError("write_19d_txt requires at least one frame")
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid frame size: {width}x{height}")

    intr_norm = intrinsic.copy()
    intr_norm[:, 0] /= width    # fx / W
    intr_norm[:, 1] /= height   # fy / H
    intr_norm[:, 2] /= width    # cx / W
    intr_norm[:, 3] /= height   # cy / H

    w2c_flat = c2w_to_w2c(extrinsic).reshape(n, 12)

    rows = np.zeros((n, 19), dtype=np.float64)
    rows[:, 0] = np.arange(n)
    rows[:, 1:5] = intr_norm
    rows[:, 5:7] = 0.0  # k1, k2
    rows[:, 7:19] = w2c_flat

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("\n")  # leading blank line (CameraCtrl convention)
        for row in rows:
            parts = [str(int(row[0]))] + [
                f"{v:.18f}" if abs(v) > 0 else "0.0" for v in row[1:]
            ]
            f.write(" ".join(parts) + "\n")
    return n
