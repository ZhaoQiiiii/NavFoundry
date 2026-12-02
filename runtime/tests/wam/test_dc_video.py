"""Tests for data_convert video utils."""

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from wam_pipeline.tasks.acquisition.data_convert.utils import video


def _write_video(path: Path, n: int, w: int = 8, h: int = 6, fps: int = 10) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(n):
        frame = np.full((h, w, 3), i % 256, dtype=np.uint8)
        vw.write(frame)
    vw.release()


class TestVideo:
    def test_probe_video(self, tmp_path: Path):
        p = tmp_path / "v.mp4"
        _write_video(p, n=5, w=8, h=6)
        n, w, h = video.probe_video(str(p))
        assert n == 5 and w == 8 and h == 6

    def test_probe_missing_raises(self, tmp_path: Path):
        with pytest.raises(RuntimeError):
            video.probe_video(str(tmp_path / "nope.mp4"))

    def test_encode_keeps_n_tail(self, tmp_path: Path):
        # 6 frames, keep 5, trim tail -> keep first 5 (indices 0..4)
        p = tmp_path / "v.mp4"
        _write_video(p, n=6)
        out = video.encode_frames_base64(str(p), n_keep=5, trim="tail")
        assert len(out) == 5
        # each entry decodes to a JPEG-decodable image
        raw = base64.b64decode(out[0])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.shape[2] == 3

    def test_encode_keeps_n_head(self, tmp_path: Path):
        # 6 frames, keep 5, trim head -> keep last 5 (indices 1..5)
        p = tmp_path / "v.mp4"
        _write_video(p, n=6)
        out = video.encode_frames_base64(str(p), n_keep=5, trim="head")
        assert len(out) == 5

    def test_encode_exact_length(self, tmp_path: Path):
        p = tmp_path / "v.mp4"
        _write_video(p, n=4)
        out = video.encode_frames_base64(str(p), n_keep=4, trim="tail")
        assert len(out) == 4


class TestEncodeByIndex:
    def _decode_gray(self, b64: str) -> float:
        raw = base64.b64decode(b64)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        return float(img.mean())  # frames written as constant value = source index

    def test_selects_given_indices_in_order(self, tmp_path: Path):
        # 6 frames each filled with its index value; select a non-contiguous subset.
        # mp4v is lossy so brightness != index exactly, but it increases strictly
        # with the source index, which proves the right frames were picked in order.
        p = tmp_path / "v.mp4"
        _write_video(p, n=6)
        out = video.encode_frames_by_index(str(p), [0, 2, 5])
        assert len(out) == 3
        vals = [self._decode_gray(b) for b in out]
        assert vals[0] < vals[1] < vals[2]
        # picking the same 3 indices in reversed order reverses the brightness order
        out_rev = video.encode_frames_by_index(str(p), [5, 2, 0])
        vals_rev = [self._decode_gray(b) for b in out_rev]
        assert vals_rev[0] > vals_rev[1] > vals_rev[2]

    def test_drops_tail_frame_via_index(self, tmp_path: Path):
        # umi real case: mp4 has N+1 frames, indices 0..N-1 select all but the last.
        p = tmp_path / "v.mp4"
        _write_video(p, n=6)
        out = video.encode_frames_by_index(str(p), list(range(5)))
        assert len(out) == 5

    def test_index_out_of_range_raises(self, tmp_path: Path):
        p = tmp_path / "v.mp4"
        _write_video(p, n=4)
        with pytest.raises(RuntimeError):
            video.encode_frames_by_index(str(p), [0, 1, 9])
