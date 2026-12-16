import cv2
import numpy as np
import pytest

from video2data.shared.io.video import extract_clip, probe, scale_filter, validate_long_edge


def test_scale_filter_landscape_and_even_rounding():
    assert scale_filter(1920, 1080, 512) == "scale=512:-2"
    assert scale_filter(1920, 1080, 513) == "scale=512:-2"
    assert scale_filter(1080, 1920, 512) == "scale=-2:512"
    assert scale_filter(320, 240, 512) is None


def test_validate_long_edge():
    assert validate_long_edge(None) == 0
    assert validate_long_edge(0) == 0
    assert validate_long_edge(512) == 512
    with pytest.raises(ValueError, match="invalid_inference_long_edge"):
        validate_long_edge(32)


def make_video(path, width=64, height=48, frames=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((height, width, 3), index, dtype=np.uint8))
    writer.release()


def test_extract_clip_scales_and_keeps_frame_count(tmp_path):
    video = tmp_path / "source.mp4"
    make_video(video)
    output = tmp_path / "scaled.mp4"
    pts = extract_clip(video, output, 0, 10, long_edge=32, source_size=(64, 48))
    stream, out_pts = probe(output)
    assert (stream["width"], stream["height"]) == (32, 24)
    assert len(pts) == 10
    assert len(out_pts) == 10


def test_extract_clip_does_not_upscale(tmp_path):
    video = tmp_path / "source.mp4"
    make_video(video)
    output = tmp_path / "same.mp4"
    extract_clip(video, output, 0, 10, long_edge=128, source_size=(64, 48))
    stream, _ = probe(output)
    assert (stream["width"], stream["height"]) == (64, 48)


def test_extract_clip_scales_portrait(tmp_path):
    video = tmp_path / "portrait.mp4"
    make_video(video, width=48, height=64)
    output = tmp_path / "portrait_scaled.mp4"
    extract_clip(video, output, 0, 10, long_edge=32, source_size=(48, 64))
    stream, _ = probe(output)
    assert (stream["width"], stream["height"]) == (24, 32)
