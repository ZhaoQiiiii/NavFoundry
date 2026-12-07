"""Tests for layout.video_key — the single source of per-video identity."""

import pytest

from video2data.common.data_io import layout


def test_returns_video_id():
    assert layout.video_key({"video_id": "abc123", "video_path": "/d/v.mp4"}) == "abc123"


def test_missing_video_id_raises():
    with pytest.raises(ValueError):
        layout.video_key({"video_path": "/d/v.mp4"})


def test_empty_video_id_raises():
    with pytest.raises(ValueError):
        layout.video_key({"video_id": "", "video_path": "/d/v.mp4"})


def test_no_fields_raises():
    with pytest.raises(ValueError):
        layout.video_key({})
