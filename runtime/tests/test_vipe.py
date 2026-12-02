"""Tests for VipeTask orchestration + the vipe_runner import contract.

These run under the pipeline venv (py3.12, no torch). The real vipe runner is
never invoked here — it is monkeypatched. The only thing we assert about
vipe_runner is that importing the module does NOT import vipe (lazy contract).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from wm_pipeline.tasks.annotation.camera_pose.task_vipe import VipeTask


def test_importing_vipe_runner_does_not_import_vipe():
    # Importing the bridge module must not pull in vipe/torch at module load,
    # so test collection works in an environment without them.
    sys.modules.pop("vipe", None)
    import wm_pipeline.tasks.annotation.camera_pose.utils.vipe_runner  # noqa: F401
    assert "vipe" not in sys.modules


def _make_task(out: Path, **cfg) -> VipeTask:
    cfg.setdefault("vipe_root", "submodules/vipe")
    cfg.setdefault("frame_skip", 1)
    cfg.setdefault("runtime", dict(num_workers=1, device="gpu", workers_per_gpu=1, overwrite=False))
    return VipeTask(input_path=Path("/tmp/in.json"), output_path=out, **cfg)


def _fake_run_single(extr, intr, w=640, h=480):
    def _run(video_path, work_dir, **kwargs):
        return extr, intr, w, h
    return _run


def test_missing_video_path(tmp_path: Path):
    out = tmp_path / "out"
    task = _make_task(out)
    result = task.process_once({"id": 1, "video_id": "vid1"})
    assert result is None

    info = json.loads((out / "log" / "info" / "vid1.json").read_text())
    cp = info["annotation_info"]["camera_pose"]
    assert cp["is_valid"] is False
    assert cp["invalid_reason"] == "missing video_path"

    delivery = json.loads((out / "output" / "vid1.json").read_text())
    assert delivery["is_valid"] is False


def test_vipe_failure_marks_invalid(tmp_path: Path, monkeypatch):
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")

    def _boom(video_path, work_dir, **kwargs):
        raise RuntimeError("slam diverged")

    monkeypatch.setattr(
        "wm_pipeline.tasks.annotation.camera_pose.task_vipe.vipe_runner.run_single",
        _boom,
    )
    task = _make_task(out)
    result = task.process_once({"video_path": str(video), "video_id": "v"})
    assert result is None

    delivery = json.loads((out / "output" / "v.json").read_text())
    assert delivery["is_valid"] is False
    info = json.loads((out / "log" / "info" / "v.json").read_text())
    cp = info["annotation_info"]["camera_pose"]
    assert cp["is_valid"] is False
    assert "slam diverged" in cp["invalid_reason"]


def test_success_writes_txt_and_backfills_path(tmp_path: Path, monkeypatch):
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")

    N = 4
    extr = np.stack([np.eye(4) for _ in range(N)])
    intr = np.tile(np.array([320.0, 320.0, 320.0, 240.0]), (N, 1))
    monkeypatch.setattr(
        "wm_pipeline.tasks.annotation.camera_pose.task_vipe.vipe_runner.run_single",
        _fake_run_single(extr, intr, w=640, h=480),
    )

    task = _make_task(out)
    item = task.process_once({"video_path": str(video), "video_id": "v"})
    assert item is not None

    txt = out / "camera_pose" / "v.txt"
    assert txt.is_file()
    assert len([ln for ln in txt.read_text().splitlines() if ln.strip()]) == N

    abs_txt = str(txt.resolve())
    assert item["camera_pose_path"] == abs_txt

    delivery = json.loads((out / "output" / "v.json").read_text())
    assert delivery["camera_pose_path"] == abs_txt
    assert delivery["is_valid"] is True
    info = json.loads((out / "log" / "info" / "v.json").read_text())
    assert info["annotation_info"]["camera_pose"]["is_valid"] is True


def test_empty_pose_marks_invalid(tmp_path: Path, monkeypatch):
    out = tmp_path / "out"
    video = tmp_path / "v.mp4"
    video.write_text("x")

    empty_extr = np.empty((0, 4, 4))
    empty_intr = np.empty((0, 4))
    monkeypatch.setattr(
        "wm_pipeline.tasks.annotation.camera_pose.task_vipe.vipe_runner.run_single",
        _fake_run_single(empty_extr, empty_intr),
    )
    task = _make_task(out)
    result = task.process_once({"video_path": str(video), "video_id": "v"})
    assert result is None
    delivery = json.loads((out / "output" / "v.json").read_text())
    assert delivery["is_valid"] is False


def test_config_params_survive_worker_reinit(tmp_path: Path):
    out = tmp_path / "out"
    task = _make_task(out, frame_skip=2, vipe_overrides={"init.intrinsics": "geocalib"})
    init_kwargs = {"input_path": task.input_path, "output_path": task.output_path, **task.params}
    rebuilt = VipeTask(**init_kwargs)
    assert rebuilt.params["frame_skip"] == 2
    assert rebuilt.params["vipe_overrides"] == {"init.intrinsics": "geocalib"}


from wm_pipeline.tasks.annotation.camera_pose.utils import vipe_runner


def test_chunk_seek_range_maps_sampled_to_real():
    # frame_start=0, skip=1: sampled range == real range, clamped to real_end
    assert vipe_runner._chunk_seek_range(0, 162, 0, 1, 300) == range(0, 162, 1)
    assert vipe_runner._chunk_seek_range(162, 300, 0, 1, 300) == range(162, 300, 1)
    # frame_start + skip>1: real = start + sampled*skip, end clamped to real_end
    assert vipe_runner._chunk_seek_range(0, 50, 10, 2, 200) == range(10, 110, 2)
    assert vipe_runner._chunk_seek_range(50, 100, 10, 2, 150) == range(110, 150, 2)


def test_assemble_from_chunks_wires_runner_output():
    # two chunks, second in an independent frame; overlap=3 should stitch them
    def _curved(n, offset=0):
        p = np.stack([np.eye(4) for _ in range(n)])
        for i in range(n):
            k = i + offset
            p[i, :3, 3] = [np.sin(0.3 * k), 0.2 * k, np.cos(0.3 * k)]
        return p

    glob = _curved(10)
    c0 = glob[0:6].copy()
    G = np.eye(4); G[:3, 3] = [4.0, -1.0, 2.0]
    c1 = np.linalg.inv(G) @ glob[3:10]
    intr0 = np.array([320.0, 320.0, 320.0, 240.0])
    intr1 = np.array([300.0, 300.0, 310.0, 230.0])
    payloads = {0: (c0, intr0), 1: (c1, intr1)}

    def run_chunk(cs, ce, k):
        return payloads[k]

    extr, intr = vipe_runner._assemble_from_chunks([(0, 6), (3, 10)], 3, run_chunk)
    assert extr.shape[0] == intr.shape[0] == 10
    assert np.allclose(extr[:, :3, 3], glob[:, :3, 3], atol=1e-8)


def test_chunk_params_survive_worker_reinit(tmp_path: Path):
    out = tmp_path / "out"
    task = _make_task(out, chunk_size=1620, overlap=81, clip_align=81)
    init_kwargs = {"input_path": task.input_path, "output_path": task.output_path, **task.params}
    rebuilt = VipeTask(**init_kwargs)
    assert rebuilt.params["chunk_size"] == 1620
    assert rebuilt.params["overlap"] == 81
    assert rebuilt.params["clip_align"] == 81


def test_chunk_params_default_off(tmp_path: Path):
    task = _make_task(tmp_path / "out")
    assert task.params["chunk_size"] == 0
    assert task.params["overlap"] == 81
    assert task.params["clip_align"] == 81
