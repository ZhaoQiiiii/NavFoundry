"""Cross-source integration: one reader over scene samples and video sequences."""

import json
from pathlib import Path

import numpy as np

from shared.sequence_data import load_sequence, read_depth_m, validate_sequence
from video2data.common.storage.local import atomic_json, sha256
from video2data.tasks.alignment.camera_pose_estimate.vipe_depth_entry import (
    write_prediction,
)
from video2data.tasks.conversion.dataset_export.sequence_data import (
    write_sequence_data,
)
from video2data.workflows.web_video_to_dataset.dataset_bundle import (
    managed_run_snapshot,
)

SHA = "a" * 64


def write_scene_sample(root, depth_mm, timestamps, p, q):
    root = Path(root)
    root.mkdir(parents=True)
    depth_mm = np.asarray(depth_mm, dtype=np.uint16)
    frames, height, width = depth_mm.shape
    np.save(root / "depth.npy", depth_mm)
    zeros = np.zeros((frames, 3), dtype=np.float32)
    np.savez(root / "trajectory.npz",
             p=np.asarray(p, dtype=np.float32), v=zeros, a=zeros, j=zeros,
             q=np.asarray(q, dtype=np.float32))
    np.save(root / "timestamps.npy",
            np.asarray(timestamps, dtype=np.float64))
    fps = None if frames < 2 else float(
        1.0 / np.median(np.diff(np.asarray(timestamps, dtype=np.float64))))
    meta = {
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
            "width": width, "height": height,
            "pitch_deg": 0.0, "pitch_source": "identity_extrinsics",
        },
        "depth_scale_m": 0.001,
        "timestamps_unit": "seconds",
        "fps": fps,
        "state_frame": "world",
        "orientation_order": "wxyz",
    }
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (root / "goal.json").write_text(json.dumps({
        "frame": "world", "position": [1.0, 2.0, 3.0],
        "orientation": [1.0, 0.0, 0.0, 0.0]}), encoding="utf-8")
    record = {
        "schema": "zero-foundry/sample-v1", "status": "ok",
        "dataset": "fixture", "scene": "scene", "group_id": "1",
        "target_index": 1, "target_type": "point", "v_cmd_mps": 1.0,
        "config": {"path": "config.yaml", "sha256": "0" * 64},
        "renderer": "gsplat", "simulator": "perfect_drone",
        "created_at_ns": 1, "frames": frames, "rgb_frames": 0,
        "depth_frames": frames, "record_color": 0, "record_depth": 1,
        "exit_code": 0,
    }
    (root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return root


def sequence_clip(source_indices, timestamps, depth, p, domain, window):
    indices = np.asarray(source_indices, dtype=np.int64)
    frames = len(indices)
    poses = np.tile(np.eye(4), (frames, 1, 1))
    poses[:, :3, 3] = np.asarray(p, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float32)
    return {
        "video_id": SHA,
        "sample_id": "video_1",
        "source_frame_range": [int(indices[0]), int(indices[-1]) + 1],
        "analysis_window_id": window,
        "coordinate_domain": domain,
        "timestamps": np.asarray(timestamps, dtype=np.float64),
        "camera_to_world": poses,
        "source_frame_indices": indices,
        "depth": depth,
        "valid": np.isfinite(depth) & (depth > 0),
        "scale_status": "predicted_metric",
        "geometry_status": "ok",
        "shot_start": 0,
        "start_reason": "window_start",
        "end_reason": "window_end",
        "time_gap_threshold_seconds": 0.15,
    }


def write_video_sequence(staging, clips):
    result = write_sequence_data(
        staging,
        [{"sample_id": "video_1", "path": "/input/a.mp4", "sha256": SHA}],
        clips, {"export_color": False})
    return result


def test_scene_and_video_load_with_identical_core_interface(tmp_path):
    p = [[0.0, 0.0, 1.0], [0.5, 0.0, 1.1], [1.0, -0.2, 1.2]]
    identity = [[1.0, 0.0, 0.0, 0.0]] * 3
    scene = write_scene_sample(
        tmp_path / "scene",
        depth_mm=[[[2500, 0]], [[30000, 1000]], [[10, 20]]],
        timestamps=[0.0, 0.1, 0.2], p=p, q=identity)
    video_depth = np.asarray(
        [[[2.5, np.nan]], [[30.0, 1.0]], [[0.01, 0.02]]],
        dtype=np.float32)
    video_clip = sequence_clip(
        [4, 5, 6], [0.0, 0.1, 0.2], video_depth, p,
        "domain_1", "window_1")
    staging = tmp_path / "video_dataset"
    result = write_video_sequence(staging, [video_clip])
    video_root = (staging / result["index"]["sequences"][0]["relative_path"])

    scene_sequence = load_sequence(scene)
    video_sequence = load_sequence(video_root)

    assert scene_sequence["schema"] == "zero-foundry/sample-v1"
    assert video_sequence["schema"] == "zero-foundry/sequence-v1"
    for sequence in (scene_sequence, video_sequence):
        assert sequence["trajectory"]["p"].shape == (3, 3)
        assert sequence["trajectory"]["q"].shape == (3, 4)
        assert sequence["timestamps"].shape == (3,)

    scene_depth = read_depth_m(scene_sequence, [0, 1])
    video_depth_rows = read_depth_m(video_sequence, [0, 1])
    np.testing.assert_allclose(scene_depth[0], video_depth_rows[0],
                               equal_nan=True)
    np.testing.assert_allclose(scene_depth[1], video_depth_rows[1],
                               equal_nan=True)
    assert scene_depth[0, 0, 0] == 2.5
    assert video_depth_rows[0, 0, 0] == 2.5
    assert np.isnan(scene_depth[0, 0, 1])
    assert np.isnan(video_depth_rows[0, 0, 1])
    assert video_depth_rows[1, 0, 0] == 30.0

    np.testing.assert_allclose(scene_sequence["trajectory"]["p"],
                               video_sequence["trajectory"]["p"], atol=1e-6)
    np.testing.assert_allclose(scene_sequence["trajectory"]["q"],
                               video_sequence["trajectory"]["q"], atol=1e-6)

    assert scene_sequence["goal"]["frame"] == "world"
    assert video_sequence["goal"] is None
    assert {"v", "a", "j"} & set(scene_sequence["trajectory"])
    assert not {"v", "a", "j"} & set(video_sequence["trajectory"])
    assert scene_sequence["meta"]["pose_subject"] == "body"
    assert video_sequence["meta"]["pose_subject"] == "camera"
    assert scene_sequence["meta"]["scale_status"] == "simulator_metric"
    assert video_sequence["meta"]["scale_status"] == "predicted_metric"
    assert scene_sequence["meta"]["state_sources"]["v"] == "simulator_odom"
    assert video_sequence["meta"]["state_sources"] == {
        "p": "vipe_estimated", "q": "vipe_estimated"}


def test_flat_and_grouped_scene_samples_share_identity_and_arrays(tmp_path):
    p = [[0.0, 0.0, 1.0], [0.5, 0.0, 1.1], [1.0, -0.2, 1.2]]
    identity = [[1.0, 0.0, 0.0, 0.0]] * 3
    depth_mm = [[[2500, 0]], [[30000, 1000]], [[10, 20]]]
    flat = write_scene_sample(
        tmp_path / "flat_scene" / "group_001_target_001",
        depth_mm=depth_mm, timestamps=[0.0, 0.1, 0.2], p=p, q=identity)
    grouped = write_scene_sample(
        tmp_path / "grouped_scene" / "1" / "1",
        depth_mm=depth_mm, timestamps=[0.0, 0.1, 0.2], p=p, q=identity)
    for directory in (flat, grouped):
        record_path = directory / "record.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record.update({"group_id": "1", "target_index": 1,
                       "sequence_id": "group_001_target_001"})
        record_path.write_text(json.dumps(record), encoding="utf-8")

    flat_sequence = load_sequence(flat)
    grouped_sequence = load_sequence(grouped)
    assert flat_sequence["sequence_id"] == "group_001_target_001"
    assert grouped_sequence["sequence_id"] == "group_001_target_001"
    np.testing.assert_array_equal(
        read_depth_m(flat_sequence, [0, 1]),
        read_depth_m(grouped_sequence, [0, 1]))
    np.testing.assert_array_equal(flat_sequence["timestamps"],
                                  grouped_sequence["timestamps"])
    np.testing.assert_allclose(flat_sequence["trajectory"]["p"],
                               grouped_sequence["trajectory"]["p"])
    np.testing.assert_allclose(flat_sequence["trajectory"]["q"],
                               grouped_sequence["trajectory"]["q"])

    keys = {
        ("scene_a", load_sequence(
            write_scene_sample(
                tmp_path / "scene_a" / "group_001_target_001",
                depth_mm=depth_mm, timestamps=[0.0, 0.1, 0.2], p=p,
                q=identity))["sequence_id"]),
        ("scene_b", load_sequence(
            write_scene_sample(
                tmp_path / "scene_b" / "group_001_target_001",
                depth_mm=depth_mm, timestamps=[0.0, 0.1, 0.2], p=p,
                q=identity))["sequence_id"]),
    }
    assert len(keys) == 2


def test_sequence_boundaries_survive_snapshot_export_and_reload(tmp_path):
    clips = [
        sequence_clip([0, 1, 2], [0.0, 0.1, 0.2],
                      np.full((3, 1, 2), 1.0, dtype=np.float32),
                      [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]],
                      "domain_1", "window_1"),
        sequence_clip([5, 6, 7], [2.0, 2.1, 2.2],
                      np.full((3, 1, 2), 2.0, dtype=np.float32),
                      [[0.5, 0.0, 1.0], [0.6, 0.0, 1.0], [0.7, 0.0, 1.0]],
                      "domain_1", "window_2"),
        sequence_clip([0, 1, 2], [0.0, 0.1, 0.2],
                      np.full((3, 1, 2), 3.0, dtype=np.float32),
                      [[0.0, 0.0, 2.0], [0.1, 0.0, 2.0], [0.2, 0.0, 2.0]],
                      "domain_2", "window_1"),
    ]
    staging = tmp_path / "snapshot_export"
    result = write_video_sequence(staging, clips)

    assert result["counts"] == {"inputs": 1, "videos": 1,
                                "sequences": 3, "frames": 9}
    rows = result["index"]["sequences"]
    assert [row["source_frame_range"] for row in rows] == [[0, 3], [0, 3], [5, 8]]
    assert {row["coordinate_domain"] for row in rows} == {"domain_1", "domain_2"}

    sequences = []
    for row in rows:
        directory = staging / row["relative_path"]
        report = validate_sequence(directory)
        assert report["passed"] is True
        sequences.append((row, load_sequence(directory)))

    expected_depth = {("domain_1", 0): 1.0, ("domain_1", 5): 2.0,
                      ("domain_2", 0): 3.0}
    for row, sequence in sequences:
        timestamps = sequence["timestamps"]
        assert len(timestamps) == 3
        assert np.all(np.diff(timestamps) <= 0.2)
        np.testing.assert_array_equal(
            sequence["trajectory"]["source_frame_indices"],
            np.arange(row["source_frame_range"][0],
                      row["source_frame_range"][1]))
        assert sequence["meta"]["coordinate_domain"] == row["coordinate_domain"]
        value = expected_depth[(row["coordinate_domain"],
                                row["source_frame_range"][0])]
        np.testing.assert_allclose(
            read_depth_m(sequence, [0]),
            np.full((1, 1, 2), value, dtype=np.float32))

    by_domain = {}
    for row, sequence in sequences:
        by_domain.setdefault(sequence["meta"]["coordinate_domain"], []).append(
            row["source_frame_range"])
    assert by_domain == {"domain_1": [[0, 3], [5, 8]],
                         "domain_2": [[0, 3]]}


def test_snapshot_boundaries_reach_reader(tmp_path):
    from types import SimpleNamespace

    run = tmp_path / "runs" / "run_1"
    shot_root = run / "artifacts/video_1/vipe/shot"
    shot_root.mkdir(parents=True)

    def write_shot(name, depth_value, timestamps, indices):
        frames = np.full((len(indices), 4, 5), depth_value, dtype=np.float32)
        poses = np.tile(np.eye(4), (len(indices), 1, 1))
        poses[:, 0, 3] = np.asarray(indices, dtype=np.float64) / 10.0
        output = shot_root / name
        write_prediction(
            output,
            iter([(index, frames[index]) for index in range(len(indices))]),
            np.asarray(timestamps, dtype=np.float64),
            np.asarray(indices, dtype=np.int64), poses)
        manifest = output / "prediction.json"
        return name + "/prediction.json", sha256(manifest)

    first_manifest, first_sha = write_shot(
        "window_1", 2.0, [0.0, 0.1, 0.2, 2.0, 2.1, 2.2], [0, 1, 2, 5, 6, 7])
    second_manifest, second_sha = write_shot(
        "window_2", 3.0, [5.0, 5.1, 5.2], [10, 11, 12])
    row = {
        "sample_id": "video_1",
        "source": {"sha256": SHA, "path": "/input/a.mp4", "kind": "video"},
        "register": {"execution": "succeeded"},
        "quality": {"execution": "succeeded", "readable": True,
                    "status": "passed", "frame_count": 13,
                    "pts": [index / 10.0 for index in range(13)],
                    "stream": {"width": 64, "height": 48}},
        "analysis": {"execution": "succeeded",
                     "artifact_dir": "artifacts/video_1/analysis",
                     "windows": [
                         {"window_id": "window_1", "start_frame": 0,
                          "end_frame_exclusive": 8, "shot_start": 0},
                         {"window_id": "window_2", "start_frame": 10,
                          "end_frame_exclusive": 13, "shot_start": 0}]},
        "vipe": {"execution": "succeeded",
                 "artifact_dir": "artifacts/video_1/vipe/shot",
                 "shots": [
                     {"execution": "succeeded",
                      "analysis_window_id": "window_1",
                      "start_frame": 0, "end_frame_exclusive": 8,
                      "prediction_manifest": first_manifest,
                      "prediction_manifest_sha256": first_sha},
                     {"execution": "succeeded",
                      "analysis_window_id": "window_2",
                      "start_frame": 10, "end_frame_exclusive": 13,
                      "prediction_manifest": second_manifest,
                      "prediction_manifest_sha256": second_sha}]},
        "qwen": {"execution": "succeeded"},
        "semantic_gate": {"execution": "succeeded"},
        "segments": {"execution": "succeeded",
                     "artifact_dir": "artifacts/video_1/segments",
                     "segments": []},
    }
    atomic_json(run / "results.json", [row])
    workflow = SimpleNamespace(
        run=run, id="run_1", code_hash="e" * 64,
        config={
            "inputs": [{"sample_id": "video_1", "path": "/input/a.mp4",
                        "sha256": SHA, "kind": "video",
                        "aliases": ["/input/a.mp4"]}],
            "parameters": {}, "trajectory": {"backend": "vipe"},
            "vipe": {"artifact_mode": "depth_pose", "commit": "abc"},
            "gpu_enabled": True,
        })
    verification = {"cpu_processing_passed": True, "blocked_stages": [],
                    "model_verification": {"passed": True}}
    snapshot = managed_run_snapshot(
        workflow, verification,
        {"export_color": False, "data_format": "sequence-v1",
         "max_gap_factor": 1.5})

    assert snapshot["processing_complete"] is True
    ranges = sorted(clip["source_frame_range"]
                    for clip in snapshot["clips"])
    assert ranges == [[0, 3], [5, 8], [10, 13]]
    assert len({clip["coordinate_domain"] for clip in snapshot["clips"]}) == 2

    staging = tmp_path / "snapshot_reader"
    result = write_sequence_data(staging, snapshot["sources"],
                                 snapshot["clips"], {"export_color": False})
    assert result["counts"] == {"inputs": 1, "videos": 1,
                                "sequences": 3, "frames": 9}
    for index_row in result["index"]["sequences"]:
        sequence = load_sequence(
            staging / index_row["relative_path"])
        assert len(sequence["timestamps"]) == 3
        assert np.all(np.diff(sequence["timestamps"]) <= 0.2)
        assert sequence["meta"]["coordinate_domain"] == \
            index_row["coordinate_domain"]
