"""mp4 decode → JPEG base64 helpers for the data-convert operator.

Mirrors the recovered convert_agilex_hdf5 logic: sequential decode, BGR→RGB,
JPEG encode, base64. Kept dependency-light (cv2 + base64).
"""

from __future__ import annotations

import base64
from typing import List, Tuple

import cv2
import numpy as np


def probe_video(path: str) -> Tuple[int, int, int]:
    """Return (frame_count, width, height); raise if unreadable."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open video: {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, w, h


def _jpeg_b64(frame_rgb: np.ndarray, quality: int) -> str:
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def encode_frames_base64(path: str, n_keep: int, trim: str, quality: int = 95) -> List[str]:
    """Decode all frames, keep exactly ``n_keep`` per ``trim``, return JPEG-base64 list.

    trim="tail": keep the first n_keep frames (drop from the tail).
    trim="head": keep the last n_keep frames (drop from the head).
    Raises RuntimeError if the video has fewer than n_keep frames.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open video: {path}")
    frames: List[np.ndarray] = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    total = len(frames)
    if total < n_keep:
        raise RuntimeError(f"video {path} has {total} frames, need >= {n_keep}")
    if trim == "tail":
        kept = frames[:n_keep]
    elif trim == "head":
        kept = frames[total - n_keep:]
    else:
        raise ValueError(f"trim must be 'tail' or 'head', got {trim!r}")
    return [_jpeg_b64(f, quality) for f in kept]


def encode_frames_by_index(path: str, indices, quality: int = 95) -> List[str]:
    """Decode the mp4 and return JPEG-base64 for exactly the frames in *indices*.

    Used when a timestep-to-frame mapping is explicit (e.g. umi's
    ``camera_frame_idx``): frame ``indices[i]`` of the mp4 is the image for
    output timestep ``i``. Indices are 0-based and taken in the given order
    (may be non-contiguous). Raises RuntimeError if any index is out of range.
    """
    idx = [int(i) for i in indices]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open video: {path}")
    frames: List[np.ndarray] = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    total = len(frames)
    if idx and (min(idx) < 0 or max(idx) >= total):
        raise RuntimeError(
            f"video {path} has {total} frames; frame index out of range "
            f"[{min(idx)}, {max(idx)}]")
    return [_jpeg_b64(frames[i], quality) for i in idx]
