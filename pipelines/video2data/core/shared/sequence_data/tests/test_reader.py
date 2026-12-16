"""Contract tests for the shared sequence reader (CPU only, no pipeline deps)."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from video2data.core.shared.sequence_data import load_sequence, read_depth_m, validate_sequence

SAMPLE_SCHEMA = "zero-foundry/sample-v1"
SEQUENCE_SCHEMA = "zero-foundry/sequence"


def scene_meta(height=2, width=5, fps=10.0):
    return {
        "camera": {
            "frame_id": "camera",
            "K": [100.0, 0.0, width / 2.0,
                  0.0, 100.0, height / 2.0,
                  0.0, 0.0, 1.0],
            "D": [0.0, 0.0, 0.0, 0.0, 0.0],
            "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "P": [100.0, 0.0, width / 2.0, 0.0,
                  0.0, 100.0, height / 2.0, 0.0,
                  0.0, 0.0, 1.0, 0.0],
            "width": width,
            "height": height,
            "pitch_deg": 0.0,
            "pitch_source": "identity_extrinsics",
        },
        "depth_scale_m": 0.001,
        "timestamps_unit": "seconds",
        "fps": fps,
        "state_frame": "world",
        "orientation_order": "wxyz",
    }


def write_scene_sample(
        root,
        timestamps=(10.0, 10.1, 10.2),
        depth_mm=None,
        rgb=False,
        record_status="ok",
        record_overrides=None,
):
    root = Path(root)
    root.mkdir(parents=True)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    frames = len(timestamps)
    if depth_mm is None:
        depth_mm = np.full((frames, 2, 5), 2000, dtype=np.uint16)
    depth_mm = np.asarray(depth_mm, dtype=np.uint16)
    height, width = depth_mm.shape[1:]
    np.save(root / "depth.npy", depth_mm)

    p = np.arange(frames * 3, dtype=np.float32).reshape(frames, 3) + 1.0
    q = np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                (frames, 1))
    v = np.full((frames, 3), 0.5, dtype=np.float32)
    a = np.full((frames, 3), 0.25, dtype=np.float32)
    j = np.full((frames, 3), 0.125, dtype=np.float32)
    np.savez(root / "trajectory.npz", p=p, v=v, a=a, j=j, q=q)
    np.save(root / "timestamps.npy", timestamps)
    if rgb:
        np.save(root / "rgb.npy",
                np.zeros((frames, height, width, 3), dtype=np.uint8))

    fps = None if frames < 2 else float(1.0 / np.median(np.diff(timestamps)))
    (root / "meta.json").write_text(
        json.dumps(scene_meta(height, width, fps)), encoding="utf-8")
    (root / "goal.json").write_text(json.dumps({
        "frame": "world",
        "position": [1.0, 2.0, 3.0],
        "orientation": [1.0, 0.0, 0.0, 0.0],
    }), encoding="utf-8")
    record = {
        "schema": SAMPLE_SCHEMA,
        "status": record_status,
        "dataset": "InteriorGS",
        "scene": "0001",
        "group_id": "1",
        "target_index": 1,
        "target_type": "point",
        "v_cmd_mps": 3.0,
        "config": {"path": "config.yaml", "sha256": "0" * 64},
        "renderer": "gsplat",
        "simulator": "perfect_drone",
        "created_at_ns": 1,
        "frames": frames,
        "rgb_frames": frames if rgb else 0,
        "depth_frames": frames,
        "record_color": 1 if rgb else 0,
        "record_depth": 1,
        "exit_code": 0,
    }
    if record_overrides:
        record.update(record_overrides)
    (root / "record.json").write_text(
        json.dumps(record), encoding="utf-8")
    return root


def sequence_meta(height=2, width=5, fps=10.0, intrinsics_source="unavailable"):
    return {
        "depth_scale_m": 1.0,
        "depth_invalid_value": "nan",
        "timestamps_unit": "seconds",
        "time_sampling": "source_pts",
        "fps": fps,
        "state_frame": "estimated_world",
        "coordinate_domain": "vipe-run-001",
        "pose_subject": "camera",
        "subject_axes": "OpenCV_right_down_forward",
        "reference_axes": "unspecified",
        "orientation_order": "wxyz",
        "orientation_semantics": "reference_from_subject",
        "scale_status": "predicted_metric",
        "ground_truth_fields": [],
        "state_sources": {"p": "vipe_estimated", "q": "vipe_estimated"},
        "goal_kind": "unavailable",
        "camera": {
            "width": width,
            "height": height,
            "intrinsics_source": intrinsics_source,
            "body_extrinsics": None,
        },
    }


def write_sequence_record(root, frames, record_color, timestamps):
    files = {}
    for name in ("depth.npy", "trajectory.npz", "timestamps.npy", "meta.json"):
        payload = (root / name).read_bytes()
        files[name] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    if record_color:
        payload = (root / "rgb.npy").read_bytes()
        files["rgb.npy"] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    record = {
        "schema": SEQUENCE_SCHEMA,
        "status": "ok",
        "producer": "video2data",
        "sequence_id": "seq-0001",
        "source_sha256": "a" * 64,
        "source_frame_range": [10, 10 + frames],
        "analysis_window_id": "window-7",
        "coordinate_domain": "vipe-run-001",
        "frames": frames,
        "record_color": record_color,
        "files": files,
    }
    (root / "record.json").write_text(
        json.dumps(record), encoding="utf-8")


def write_video_sequence(
        root,
        timestamps=(0.0, 0.25, 0.75),
        depth=None,
        intrinsics=None,
        native_intrinsics=None,
        color=False,
        record_overrides=None,
        meta_overrides=None,
        record_status="ok",
        two_frames_min=True,
):
    root = Path(root)
    root.mkdir(parents=True)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    frames = len(timestamps)
    if depth is None:
        depth = np.full((frames, 2, 5), 2.0, dtype=np.float32)
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape[1:]
    np.save(root / "depth.npy", depth)

    p = (np.arange(frames * 3, dtype=np.float64).reshape(frames, 3) + 0.5)
    q = np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (frames, 1))
    trajectory = {
        "p": p,
        "q": q,
        "source_frame_indices": np.arange(10, 10 + frames, dtype=np.int64),
    }
    if intrinsics is not None:
        trajectory["intrinsics"] = np.asarray(intrinsics)
    if native_intrinsics is not None:
        trajectory["native_intrinsics"] = np.asarray(native_intrinsics)
    np.savez(root / "trajectory.npz", **trajectory)
    np.save(root / "timestamps.npy", timestamps)
    if color:
        np.save(root / "rgb.npy",
                np.zeros((frames, height, width, 3), dtype=np.uint8))

    fps = float(1.0 / np.median(np.diff(timestamps))) if frames > 1 else None
    meta = sequence_meta(
        height, width, fps,
        "trajectory" if intrinsics is not None else "unavailable")
    if native_intrinsics is not None:
        meta["camera"]["native_intrinsics_space"] = "unverified"
    if meta_overrides:
        meta.update(meta_overrides)
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    write_sequence_record(root, frames, color, timestamps)
    if record_overrides or record_status != "ok":
        record = json.loads((root / "record.json").read_text())
        record["status"] = record_status
        record.update(record_overrides or {})
        (root / "record.json").write_text(
            json.dumps(record), encoding="utf-8")
    return root


def test_scene_sample_preserves_state_and_task_goal(tmp_path):
    directory = write_scene_sample(tmp_path / "sample")

    sequence = load_sequence(directory)

    assert sequence["schema"] == SAMPLE_SCHEMA
    assert sequence["sequence_id"] == "sample"
    assert sequence["directory"] == directory.resolve()
    with np.load(directory / "trajectory.npz") as data:
        for key in ("p", "v", "a", "j", "q"):
            np.testing.assert_array_equal(sequence["trajectory"][key], data[key])
    meta = sequence["meta"]
    assert meta["pose_subject"] == "body"
    assert meta["state_frame"] == "world"
    assert meta["scale_status"] == "simulator_metric"
    assert meta["ground_truth_fields"] == ["depth", "p", "v", "q"]
    assert meta["state_sources"]["p"] == "simulator_odom"
    assert meta["state_sources"]["v"] == "simulator_odom"
    assert meta["state_sources"]["q"] == "simulator_odom"
    assert meta["state_sources"]["a"] == "finite_difference"
    assert meta["state_sources"]["j"] == "finite_difference"
    assert meta["goal_kind"] == "task"
    assert meta["time_sampling"] == "uniform"
    assert sequence["goal"] == {
        "frame": "world",
        "position": [1.0, 2.0, 3.0],
        "orientation": [1.0, 0.0, 0.0, 0.0],
    }
    assert sequence["rgb_path"] is None
    assert sequence["depth_path"].is_file()
    np.testing.assert_allclose(
        sequence["trajectory"]["intrinsics"][0],
        np.asarray(meta["camera"]["K"], dtype=np.float64).reshape(3, 3),
    )


def test_depth_encodings_decode_to_same_meters(tmp_path):
    scene_depth = np.asarray(
        [[[2000, 0], [2000, 500]], [[2000, 0], [2000, 500]]],
        dtype=np.uint16)
    scene = write_scene_sample(
        tmp_path / "scene", timestamps=(10.0, 10.1), depth_mm=scene_depth)
    video_depth = np.asarray(
        [[[2.0, np.nan], [2.0, 0.5]]] * 3, dtype=np.float32)
    video = write_video_sequence(tmp_path / "video", depth=video_depth)

    scene_rows = read_depth_m(load_sequence(scene), [0, 1])
    video_rows = read_depth_m(load_sequence(video), [0, 1])

    assert scene_rows.dtype == np.float32
    assert video_rows.dtype == np.float32
    assert scene_rows[0, 0, 0] == 2.0
    assert video_rows[0, 0, 0] == 2.0
    assert np.isnan(scene_rows[0, 0, 1])
    assert np.isnan(scene_rows[1, 0, 1])
    assert np.isnan(video_rows[0, 0, 1])
    assert video_rows[1, 1, 1] == 0.5


def test_missing_video_goal_and_derivatives_remain_absent(tmp_path):
    video = write_video_sequence(tmp_path / "video")

    sequence = load_sequence(video)

    assert sequence["goal"] is None
    assert "v" not in sequence["trajectory"]
    assert "a" not in sequence["trajectory"]
    assert "j" not in sequence["trajectory"]
    assert sequence["meta"]["goal_kind"] == "unavailable"
    assert sequence["meta"]["ground_truth_fields"] == []
    assert sequence["meta"]["state_sources"] == {
        "p": "vipe_estimated", "q": "vipe_estimated"}
    assert not (video / "goal.json").exists()


def test_unknown_schema_is_rejected(tmp_path):
    root = write_scene_sample(
        tmp_path / "sample",
        record_overrides={"schema": "other/sample-v0"})

    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("schema" in error for error in report["errors"])
    with pytest.raises(ValueError, match="schema"):
        load_sequence(root)


def test_missing_record_is_rejected(tmp_path):
    root = write_scene_sample(tmp_path / "sample")
    (root / "record.json").unlink()

    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("record.json" in error for error in report["errors"])
    with pytest.raises(ValueError):
        load_sequence(root)


def test_incomplete_record_is_rejected(tmp_path):
    root = write_scene_sample(
        tmp_path / "sample", record_status="failed")

    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("status" in error for error in report["errors"])
    with pytest.raises(ValueError):
        load_sequence(root)


def test_corrupt_file_or_wrong_row_count_is_rejected(tmp_path):
    root = write_video_sequence(tmp_path / "video")
    depth = np.load(root / "depth.npy")
    depth[0, 0, 0] = 3.0
    np.save(root / "depth.npy", depth)

    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("sha256" in error for error in report["errors"])

    other = write_video_sequence(tmp_path / "video2")
    trajectory = dict(np.load(other / "trajectory.npz"))
    np.savez(other / "trajectory.npz",
             p=trajectory["p"][:1],
             q=trajectory["q"][:1],
             source_frame_indices=trajectory["source_frame_indices"][:1])
    report = validate_sequence(other)
    assert report["passed"] is False
    assert any("frame" in error for error in report["errors"])


def test_reader_survives_directory_move(tmp_path, monkeypatch):
    root = write_video_sequence(tmp_path / "original" / "video")
    moved = tmp_path / "relocated" / "video"
    moved.parent.mkdir()
    shutil.move(str(root), str(moved))
    monkeypatch.chdir(tmp_path)

    sequence = load_sequence(moved)

    assert sequence["directory"] == moved.resolve()
    assert read_depth_m(sequence, [2]).shape == (1, 2, 5)


def test_variable_scene_timeline_is_not_declared_uniform(tmp_path):
    irregular = write_scene_sample(
        tmp_path / "irregular",
        timestamps=(0.0, 0.1, 0.35, 0.6))
    uniform = write_scene_sample(
        tmp_path / "uniform",
        timestamps=(0.0, 0.1, 0.2, 0.3))

    assert load_sequence(irregular)["meta"]["time_sampling"] == "observed"
    assert load_sequence(uniform)["meta"]["time_sampling"] == "uniform"


def test_invalid_depth_rows_are_rejected(tmp_path):
    sequence = load_sequence(write_video_sequence(tmp_path / "video"))

    for rows in ([-1], [3], [True], [1.0], ["0"]):
        with pytest.raises(ValueError):
            read_depth_m(sequence, rows)


def test_sequence_rejects_nonpositive_or_inf_depth(tmp_path):
    for value in (0.0, -1.0, np.inf):
        root = write_video_sequence(
            tmp_path / ("bad-%s" % str(value).replace(".", "_")),
            depth=np.full((3, 2, 5), value, dtype=np.float32))
        report = validate_sequence(root)
        assert report["passed"] is False, value
        with pytest.raises(ValueError):
            load_sequence(root)


def test_scene_symlink_escape_is_rejected(tmp_path):
    root = write_scene_sample(tmp_path / "scene")
    outside = tmp_path / "outside.npy"
    np.save(outside, np.full((3, 2, 5), 2000, dtype=np.uint16))
    depth = root / "depth.npy"
    depth.unlink()
    depth.symlink_to(outside)

    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("escapes" in error for error in report["errors"])
    with pytest.raises(ValueError, match="escapes"):
        load_sequence(root)


def test_record_symlink_escape_is_rejected(tmp_path):
    root = write_scene_sample(tmp_path / "scene")
    outside = write_scene_sample(tmp_path / "outside")
    record = root / "record.json"
    record.unlink()
    record.symlink_to(outside / "record.json")

    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("escapes" in error for error in report["errors"])
    with pytest.raises(ValueError, match="escapes"):
        load_sequence(root)


def test_old_sequence_v1_record_is_rejected(tmp_path):
    root = write_video_sequence(tmp_path / "video")
    record = json.loads((root / "record.json").read_text())
    record["schema"] = "zero-foundry/sequence-v1"
    (root / "record.json").write_text(json.dumps(record), encoding="utf-8")

    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("schema" in error for error in report["errors"])
    with pytest.raises(ValueError, match="schema"):
        load_sequence(root)


def test_single_frame_video_sequence_is_rejected_but_scene_is_readable(
        tmp_path):
    video = write_video_sequence(tmp_path / "video", timestamps=(1.0,))
    scene = write_scene_sample(tmp_path / "scene", timestamps=(1.0,))

    report = validate_sequence(video)
    assert report["passed"] is False
    assert any("two frames" in error or "frames" in error
               for error in report["errors"])
    assert load_sequence(scene)["meta"]["fps"] is None
