"""防止把抽帧标注或固定 32 张图片重新当成连续视频输入。"""
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
import pytest
from video2data.core.stages.register.sources.sample_sets import continuous_sequences,sequence,validate_source_policy
from video2data.shared.storage.local import sha256


def names(start,end,trajectory='P000'):
    return [f'{trajectory}/image_lcam_front/{i:06d}_lcam_front.png' for i in range(start,end)]


def test_whole_trajectory_is_not_cut_to_32_frames():
    seq=names(0,423)
    assert continuous_sequences(seq)==[seq]


def test_gap_is_not_silently_bridged_and_short_fragments_are_omitted():
    seq=names(0,200)+names(201,450)+names(500,520)
    result=continuous_sequences(seq)
    assert [len(x) for x in result]==[200,249]
    assert result[1][0].endswith('000201_lcam_front.png')


def test_duplicate_source_frame_breaks_continuity():
    with pytest.raises(ValueError,match='duplicate_native_frame_index'):
        continuous_sequences(names(0,160)+names(159,320))


def test_images_are_paused_before_cache_reuse():
    with pytest.raises(ValueError,match='original_recording'):
        validate_source_policy(Namespace(source='auair',allow_native_sequence=True))
    with pytest.raises(ValueError,match='paused'):
        validate_source_policy(Namespace(source='tartanair',allow_native_sequence=False))
    validate_source_policy(Namespace(source='tartanair',allow_native_sequence=True))
    validate_source_policy(Namespace(source='spatialvid',allow_native_sequence=False))


def test_source_preparation_cli_keeps_arguments(tmp_path):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[4])
    result = subprocess.run(
        [sys.executable, "-m",
         "video2data.core.stages.register.sources.sample_sets", "--help"],
        cwd=tmp_path, env=environment, capture_output=True, text=True,
        timeout=30)
    assert result.returncode == 0, result.stderr
    for flag in ("--root", "--count", "--candidate-cache",
                 "--reuse-manifest", "--video-root", "--annotation",
                 "--download-workers", "--environments",
                 "--allow-native-sequence"):
        assert flag in result.stdout
    for source in ("spatialvid", "internal", "tartanair", "auair",
                   "sekai-game"):
        assert source in result.stdout


def test_native_sequence_sidecar_provenance_is_preserved(tmp_path):
    import cv2
    import numpy as np

    frames = []
    for index in range(3):
        path = tmp_path / f"frame_{index}.png"
        cv2.imwrite(str(path), np.zeros((16, 16, 3), dtype=np.uint8))
        frames.append(str(path))
    native = {
        "origin": "https://example.invalid/archive.zip", "episode": "P000",
        "frame_range": [0, 3], "sequence_policy": "whole_contiguous_run_v2",
        "source_fps": 10, "timing_reference": "https://example.invalid",
    }
    row = sequence(tmp_path / "out", "tartanair_v2", "seq_0000",
                   frames, native)
    assert row["kind"] == "tartanair_v2"
    assert row["source_kind"] == "native_image_sequence_rendered_for_review"
    assert row["source_episode"] == "P000"
    assert row["native_sequence_policy"] == "whole_contiguous_run_v2"
    assert row["source_fps"] == 10
    assert row["timing_scope"].startswith(
        "Relative time from documented 10 Hz")
    sidecar, = row["sidecars"]
    assert sidecar["role"] == "native_frames"
    assert sidecar["path"] == str(tmp_path / "out/seq_0000/native_frames.json")
    assert sidecar["sha256"] == sha256(sidecar["path"])
