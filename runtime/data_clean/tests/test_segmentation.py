"""Tests for FixedClipTask (fixed-length segmentation operator)."""

import json
from pathlib import Path

import cv2
import numpy as np

from wm_pipeline.tasks.segmentation.task_fixed_clip import FixedClipTask


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------

class FakeCap:
    """Minimal cv2.VideoCapture stand-in yielding ``n_frames`` frames."""

    def __init__(self, n_frames: int) -> None:
        self.n = n_frames
        self.i = 0

    def isOpened(self) -> bool:
        return self.n > 0

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self.n)
        return 0.0

    def read(self):
        if self.i < self.n:
            self.i += 1
            return True, np.full((4, 4, 3), self.i % 256, dtype=np.uint8)
        return False, None

    def release(self) -> None:
        pass


def _patch_capture(monkeypatch, n_frames: int) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: FakeCap(n_frames))


def _make_task(out: Path, **cfg) -> FixedClipTask:
    cfg.setdefault("clip_len", 81)
    cfg.setdefault("num_sample_frames", 8)
    cfg.setdefault("runtime", dict(num_workers=1, device="cpu", workers_per_gpu=1, overwrite=False))
    return FixedClipTask(input_path=Path("/tmp/in.json"), output_path=out, **cfg)


# ===================================================================
# Tests
# ===================================================================


def test_missing_video_path(tmp_path: Path) -> None:
    """Item without video_path -> returns None, is_valid=False, no segments."""
    out = tmp_path / "out"
    task = _make_task(out)
    result = task.process_once({"id": 1, "video_id": "vid1"})
    assert result is None

    info = json.loads((out / "log" / "info" / "vid1.json").read_text())
    fc = info["segmentation_info"]["clip"]
    assert fc["is_valid"] is False
    assert fc["invalid_reason"] == "missing video_path"

    delivery = json.loads((out / "output" / "vid1.json").read_text())
    assert delivery["is_valid"] is False


def test_unreadable_video(tmp_path: Path, monkeypatch) -> None:
    """Unopenable video -> invalid."""
    _patch_capture(monkeypatch, 0)
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")
    result = _make_task(out).process_once({"video_path": str(video), "video_id": "v"})
    assert result is None
    delivery = json.loads((out / "output" / "v.json").read_text())
    assert delivery["is_valid"] is False


def test_segments_count_and_bounds(tmp_path: Path, monkeypatch) -> None:
    """200 frames, clip_len=81 -> 2 full clips + 1 invalid tail clip, inclusive end_idx."""
    _patch_capture(monkeypatch, 200)
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")
    item = _make_task(out, clip_len=81, num_sample_frames=8).process_once(
        {"video_path": str(video), "video_id": "v"}
    )
    segs = item["segments"]
    assert len(segs) == 3
    assert segs[0] == {"segment_id": "clip_0000", "start_idx": 0, "end_idx": 80, "is_valid": True}
    assert segs[1] == {"segment_id": "clip_0001", "start_idx": 81, "end_idx": 161, "is_valid": True}
    assert segs[2] == {"segment_id": "clip_0002", "start_idx": 162, "end_idx": 199, "is_valid": False}
    assert item["is_valid"] is True


def test_exact_multiple_no_tail(tmp_path: Path, monkeypatch) -> None:
    """total_frames an exact multiple of clip_len -> only full clips, no tail segment."""
    _patch_capture(monkeypatch, 162)  # 2 * 81, no remainder
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")
    item = _make_task(out, clip_len=81, num_sample_frames=8).process_once(
        {"video_path": str(video), "video_id": "v"}
    )
    segs = item["segments"]
    assert len(segs) == 2
    assert all(s["is_valid"] for s in segs)
    assert segs[-1] == {"segment_id": "clip_0001", "start_idx": 81, "end_idx": 161, "is_valid": True}
    assert item["is_valid"] is True


def test_too_short_video(tmp_path: Path, monkeypatch) -> None:
    """Fewer frames than clip_len -> single invalid tail clip covering the whole video."""
    _patch_capture(monkeypatch, 40)
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")
    item = _make_task(out, clip_len=81).process_once({"video_path": str(video), "video_id": "v"})
    assert item is not None
    assert item["segments"] == [
        {"segment_id": "clip_0000", "start_idx": 0, "end_idx": 39, "is_valid": False}
    ]
    assert item["is_valid"] is False

    delivery = json.loads((out / "output" / "v.json").read_text())
    assert delivery["segments"] == [
        {"segment_id": "clip_0000", "start_idx": 0, "end_idx": 39, "is_valid": False}
    ]
    assert delivery["is_valid"] is False
    info = json.loads((out / "log" / "info" / "v.json").read_text())
    fc = info["segmentation_info"]["clip"]
    assert fc["is_valid"] is False
    assert fc["invalid_reason"] == "video too short"
    # No frames extracted for the invalid tail clip.
    assert not (out / "frames" / "v").exists()


def test_segment_id_maps_to_frame_folder(tmp_path: Path, monkeypatch) -> None:
    """Each valid segment's segment_id matches its extracted-frame folder name."""
    _patch_capture(monkeypatch, 162)  # 2 full clips, no tail
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")
    item = _make_task(out, clip_len=81, num_sample_frames=8).process_once(
        {"video_path": str(video), "video_id": "v"}
    )
    for seg in item["segments"]:
        clip_dir = out / "frames" / "v" / seg["segment_id"]
        assert clip_dir.is_dir()
        assert list(clip_dir.glob("*.png"))


def test_frame_folder_keyed_by_video_id(tmp_path: Path, monkeypatch) -> None:
    """With video_id present, frames land under the md5 key (not the basename),
    and the caption-side resolver reads back the same dir."""
    from wm_pipeline.tasks.annotation.caption.utils import frames as fs

    _patch_capture(monkeypatch, 162)  # 2 full clips, no tail
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")
    item = _make_task(out, clip_len=81, num_sample_frames=8).process_once(
        {"video_path": str(video), "video_id": "md5abc"}
    )
    for seg in item["segments"]:
        assert (out / "frames" / "md5abc" / seg["segment_id"]).is_dir()
    assert not (out / "frames" / "v").exists()
    # caption resolver finds the frames via the same video_key.
    assert fs.segment_frames(out, item, item["segments"][0])


def test_extracted_frames(tmp_path: Path, monkeypatch) -> None:
    """Each clip extracts first+last+evenly-spaced middle frames to frames/."""
    _patch_capture(monkeypatch, 100)  # 1 clip of 81, remainder dropped
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")
    _make_task(out, clip_len=81, num_sample_frames=8).process_once(
        {"video_path": str(video), "video_id": "v"}
    )

    clip_dir = out / "frames" / "v" / "clip_0000"
    saved = sorted(p.name for p in clip_dir.glob("*.png"))
    # np.linspace(0, 80, 8).round() -> 0,11,23,34,46,57,69,80 (global == local for clip 0)
    expected_local = np.unique(np.linspace(0, 80, 8).round().astype(int))
    assert len(saved) == len(expected_local)
    assert saved[0] == f"{expected_local[0]:08d}.png"
    assert saved[-1] == f"{expected_local[-1]:08d}.png"
    # The invalid tail clip (frames 81..99) gets no extracted-frame folder.
    assert not (out / "frames" / "v" / "clip_0001").exists()


def test_config_params_survive_worker_reinit(tmp_path: Path) -> None:
    """Custom params must round-trip through BaseTask.run()'s worker re-init.

    Workers rebuild the task from ``{input_path, output_path, **self.params}``,
    so clip_len/num_sample_frames must live in ``self.params``.
    """
    out = tmp_path / "out"
    task = _make_task(out, clip_len=49, num_sample_frames=4)
    init_kwargs = {
        "input_path": task.input_path,
        "output_path": task.output_path,
        **task.params,
    }
    rebuilt = FixedClipTask(**init_kwargs)
    assert rebuilt.clip_len == 49
    assert rebuilt.num_sample_frames == 4

