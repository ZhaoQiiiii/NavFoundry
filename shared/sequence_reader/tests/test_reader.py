import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from shared.sequence_reader import (
    load_sequence,
    normalize_pose_sequence,
    read_depth_m,
    validate_sequence,
)

SEQUENCE_SCHEMA = "sequence"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_sequence(root, *, frames=3, rgb=False, normalize=False, **overrides):
    root = Path(root)
    root.mkdir(parents=True)
    depth = np.full((frames, 2, 3), 2.5, dtype=np.float32)
    depth[0, 0, 1] = np.nan
    np.save(root / "depth.npy", depth)
    np.save(root / "timestamps.npy",
            np.arange(frames, dtype=np.float64) * 0.1)
    p = np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                    [0.2, 0.0, 0.0]][:frames], dtype=np.float64)
    q = np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)).astype(np.float64)
    trajectory = {
        "p": p,
        "q": q,
        "v": np.zeros((frames, 3), dtype=np.float64),
        "a": np.zeros((frames, 3), dtype=np.float64),
        "j": np.zeros((frames, 3), dtype=np.float64),
    }
    world = np.eye(4).tolist()
    if normalize:
        normalized, world = normalize_pose_sequence(
            p, q, v=trajectory["v"], a=trajectory["a"], j=trajectory["j"])
        trajectory.update(normalized)
    np.savez(root / "trajectory.npz", **trajectory)
    meta = {
        "depth_scale_m": 1.0,
        "depth_invalid_value": "nan",
        "timestamps_unit": "seconds",
        "time_sampling": "uniform",
        "fps": 10.0 if frames > 1 else None,
        "state_frame": "world",
        "coordinate_domain": "domain-1",
        "pose_subject": "camera",
        "subject_axes": "OpenCV_right_down_forward",
        "reference_axes": "unspecified",
        "orientation_order": "wxyz",
        "orientation_semantics": "reference_from_subject",
        "scale_status": "predicted_metric",
        "ground_truth_fields": [],
        "state_sources": {
            "p": "vipe_estimated",
            "q": "vipe_estimated",
            "v": "finite_difference",
            "a": "finite_difference",
            "j": "finite_difference",
        },
        "world_from_sequence": world,
        "camera": {
            "width": 3,
            "height": 2,
            "intrinsics_source": "unavailable",
            "body_extrinsics": None,
        },
    }
    if rgb:
        np.save(root / "rgb.npy",
                np.full((frames, 2, 3, 3), 128, dtype=np.uint8))
    files = {}
    for name in ("depth.npy", "trajectory.npz", "timestamps.npy"):
        path = root / name
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    files["meta.json"] = {"bytes": (root / "meta.json").stat().st_size,
                          "sha256": sha256(root / "meta.json")}
    if rgb:
        path = root / "rgb.npy"
        files["rgb.npy"] = {"bytes": path.stat().st_size,
                            "sha256": sha256(path)}
    record = {
        "schema": SEQUENCE_SCHEMA,
        "status": "ok",
        "producer": "video2data",
        "sequence_id": "sequence_a",
        "coordinate_domain": "domain-1",
        "frames": frames,
        "record_color": bool(rgb),
        "files": files,
    }
    (root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return root


def rewrite_json(path, **updates):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    payload.update(updates)
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


def rewrite_record_files(root):
    record_path = Path(root) / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    names = ["depth.npy", "trajectory.npz", "timestamps.npy", "meta.json"]
    if (Path(root) / "rgb.npy").is_file():
        names.append("rgb.npy")
    record["files"] = {
        name: {"bytes": (Path(root) / name).stat().st_size,
               "sha256": sha256(Path(root) / name)}
        for name in names
    }
    record_path.write_text(json.dumps(record), encoding="utf-8")


def test_unified_sequence_loads_without_goal(tmp_path):
    root = write_sequence(tmp_path / "sequence", rgb=True)
    report = validate_sequence(root)
    assert report == {
        "passed": True, "errors": [], "schema": SEQUENCE_SCHEMA, "frames": 3}
    sequence = load_sequence(root)
    assert sequence["schema"] == SEQUENCE_SCHEMA
    assert sequence["sequence_id"] == "sequence_a"
    assert sequence["trajectory"]["p"].dtype == np.float64
    assert sequence["trajectory"]["q"].dtype == np.float64
    assert "goal" not in sequence
    assert not (root / "goal.json").exists()
    rows = read_depth_m(sequence, [0, 1])
    assert rows.dtype == np.float32
    assert rows.shape == (2, 2, 3)
    assert np.isnan(rows[0, 0, 1])
    assert rows[1, 0, 0] == 2.5


def test_single_frame_allows_null_fps(tmp_path):
    root = write_sequence(tmp_path / "sequence", frames=1)
    assert validate_sequence(root)["passed"] is True
    assert load_sequence(root)["meta"]["fps"] is None


def test_old_sample_schema_is_rejected(tmp_path):
    root = write_sequence(tmp_path / "sequence")
    rewrite_json(root / "record.json", schema="nav-foundry/sample-v1")
    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("record.schema" in error for error in report["errors"])


def test_depth_dtype_inf_and_nonpositive_are_rejected(tmp_path):
    root = write_sequence(tmp_path / "dtype")
    np.save(root / "depth.npy", np.zeros((3, 2, 3), dtype=np.uint16))
    rewrite_record_files(root)
    assert any("float32" in error
               for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "inf")
    values = np.load(root / "depth.npy")
    values[0, 0, 0] = np.inf
    np.save(root / "depth.npy", values)
    rewrite_record_files(root)
    assert any("Inf" in error for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "zero")
    values = np.load(root / "depth.npy")
    values[0, 0, 0] = 0.0
    np.save(root / "depth.npy", values)
    rewrite_record_files(root)
    assert any("positive" in error for error in validate_sequence(root)["errors"])


def test_trajectory_contract_checks_dtype_fields_and_quaternion(tmp_path):
    root = write_sequence(tmp_path / "positions")
    with np.load(root / "trajectory.npz") as data:
        arrays = {key: np.array(data[key]) for key in data.files}
    arrays["p"] = arrays["p"].astype(np.float32)
    np.savez(root / "trajectory.npz", **arrays)
    rewrite_record_files(root)
    assert any("p dtype must be float64"
               for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "missing")
    with np.load(root / "trajectory.npz") as data:
        arrays = {key: np.array(data[key]) for key in data.files if key != "q"}
    np.savez(root / "trajectory.npz", **arrays)
    rewrite_record_files(root)
    assert any("missing q" in error for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "unknown")
    with np.load(root / "trajectory.npz") as data:
        arrays = {key: np.array(data[key]) for key in data.files}
    arrays["bogus"] = np.zeros((3, 2), dtype=np.float64)
    np.savez(root / "trajectory.npz", **arrays)
    rewrite_record_files(root)
    assert any("unknown fields" in error for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "quaternion")
    with np.load(root / "trajectory.npz") as data:
        arrays = {key: np.array(data[key]) for key in data.files}
    arrays["q"] = arrays["q"] * 2.0
    np.savez(root / "trajectory.npz", **arrays)
    rewrite_record_files(root)
    assert any("unit norm" in error for error in validate_sequence(root)["errors"])


def test_meta_contract_rejects_missing_extra_and_bad_fields(tmp_path):
    root = write_sequence(tmp_path / "missing")
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["world_from_sequence"]
    meta_path.write_text(json.dumps(meta))
    rewrite_record_files(root)
    assert any("meta.json fields" in error
               for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "extra")
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["extra"] = 1
    meta_path.write_text(json.dumps(meta))
    rewrite_record_files(root)
    assert any("meta.json fields" in error
               for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "frame")
    rewrite_json(root / "meta.json", state_frame="estimated_world")
    rewrite_record_files(root)
    assert any("state_frame" in error
               for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "world")
    rewrite_json(root / "meta.json",
                 world_from_sequence=[[2, 0, 0, 0], [0, 1, 0, 0],
                                      [0, 0, 1, 0], [0, 0, 0, 1]])
    rewrite_record_files(root)
    assert any("rigid" in error for error in validate_sequence(root)["errors"])


def test_record_files_and_colour_bool_are_checked(tmp_path):
    root = write_sequence(tmp_path / "badhash")
    record_path = root / "record.json"
    record = json.loads(record_path.read_text())
    record["files"]["depth.npy"]["sha256"] = "0" * 64
    record_path.write_text(json.dumps(record))
    assert any("does not match" in error
               for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "color")
    rewrite_json(root / "record.json", record_color=0)
    assert any("record_color" in error
               for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "producer")
    rewrite_json(root / "record.json", producer="other")
    assert any("producer" in error for error in validate_sequence(root)["errors"])

    root = write_sequence(tmp_path / "exit")
    rewrite_json(root / "record.json", exit_code=2)
    assert any("exit_code" in error for error in validate_sequence(root)["errors"])


def test_rgb_metadata_checks_and_optional_rgb(tmp_path):
    root = write_sequence(tmp_path / "rgb", rgb=True)
    assert load_sequence(root)["rgb_path"] == (root / "rgb.npy").resolve()
    np.save(root / "rgb.npy", np.zeros((3, 2, 3, 4), dtype=np.uint8))
    rewrite_record_files(root)
    assert any("rgb.npy" in error for error in validate_sequence(root)["errors"])


def test_meta_camera_intrinsics_broadcast(tmp_path):
    root = write_sequence(tmp_path / "camera")
    meta = json.loads((root / "meta.json").read_text())
    from shared.sequence_reader.contract import SEQUENCE_META_FIELDS
    meta["camera"] = {
        "width": 3, "height": 2, "intrinsics_source": "meta_camera",
        "body_extrinsics": None, "frame_id": "camera",
        "K": [10.0, 0.0, 1.5, 0.0, 10.0, 1.0, 0.0, 0.0, 1.0],
        "D": [0.0, 0.0, 0.0, 0.0, 0.0],
        "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "P": [10.0, 0.0, 1.5, 0.0, 0.0, 10.0, 1.0, 0.0,
              0.0, 0.0, 1.0, 0.0],
        "pitch_deg": 0.0, "pitch_source": "identity_extrinsics",
    }
    assert set(meta) == SEQUENCE_META_FIELDS
    (root / "meta.json").write_text(json.dumps(meta))
    rewrite_record_files(root)
    sequence = load_sequence(root)
    assert sequence["trajectory"]["intrinsics"].shape == (3, 3, 3)
    np.testing.assert_array_equal(
        sequence["trajectory"]["intrinsics"][0],
        np.asarray([[10.0, 0.0, 1.5], [0.0, 10.0, 1.0], [0.0, 0.0, 1.0]]))


def test_move_safe_and_row_validation(tmp_path):
    root = write_sequence(tmp_path / "original", rgb=True)
    moved = tmp_path / "moved"
    shutil.move(str(root), moved)
    sequence = load_sequence(moved)
    assert read_depth_m(sequence, [2]).shape == (1, 2, 3)
    for rows in ([-1], [3], [True], [1.5]):
        with pytest.raises(ValueError):
            read_depth_m(sequence, rows)
    assert read_depth_m(sequence, []).shape == (0, 2, 3)


def test_normalize_pose_sequence_anchors_first_frame(tmp_path):
    p = np.asarray([[1.0, 2.0, 3.0], [1.2, 2.1, 3.2]], dtype=np.float64)
    q = np.asarray([[1.0, 0.0, 0.0, 0.0],
                    [0.9238795325, 0.0, 0.0, 0.3826834324]],
                   dtype=np.float64)
    velocity = np.asarray([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]],
                          dtype=np.float64)
    distance, world = normalize_pose_sequence(p, q, v=velocity)
    np.testing.assert_allclose(distance["p"][0], [0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(distance["q"][0], [1, 0, 0, 0], atol=1e-12)
    matrix = np.asarray(world)
    restored = distance["p"] @ matrix[:3, :3].T + matrix[:3, 3]
    np.testing.assert_allclose(restored, p, atol=1e-12)
    np.testing.assert_allclose(
        distance["v"] @ matrix[:3, :3].T, velocity, atol=1e-12)
    np.testing.assert_allclose(distance["q"][1],
                               [0.9238795325, 0.0, 0.0, 0.3826834324],
                               atol=1e-9)


def test_normalized_output_passes_contract(tmp_path):
    root = write_sequence(tmp_path / "normalized", normalize=True)
    assert validate_sequence(root)["passed"] is True
    sequence = load_sequence(root)
    np.testing.assert_allclose(sequence["trajectory"]["p"][0], [0, 0, 0])
    np.testing.assert_allclose(sequence["trajectory"]["q"][0], [1, 0, 0, 0])


def valid_caption_payload(root):
    from shared.sequence_caption.schema import (
        CAPTION_SCHEMA, MOTION_VOCABULARY,
    )
    root = Path(root)
    record = json.loads((root / "record.json").read_text(encoding="utf-8"))
    timestamps = np.load(root / "timestamps.npy")
    end_time = float(timestamps[-1])
    return {
        "schema": CAPTION_SCHEMA,
        "sequence_id": record["sequence_id"],
        "generated_at": "2026-12-19T00:00:00+00:00",
        "caption_type": "trajectory_motion_with_semantic",
        "motion": {
            "vocabulary": list(MOTION_VOCABULARY),
            "instructions": [{
                "start_frame": 0, "end_frame": len(timestamps),
                "start_time": 0.0, "end_time": end_time,
                "instructions": ["stay"],
            }],
            "summary": "0.00-%.2fs: stay" % end_time,
            "parameters": {
                "intervals": [1, 3, 5],
                "alphas": [0.03, 0.05, 0.1],
                "translation_scale": 1.1,
                "min_translation_threshold": 0.01,
                "rotation_threshold_deg": 1.5,
                "max_instructions": 4,
            },
            "generator": {
                "name": "trajectory-motion-template", "version": "1",
            },
        },
        "semantic": {
            "camera_motion": "The camera stays still.",
            "scene_summary": "A simple test scene.",
            "motion_trends": ["stay"],
            "scene_keywords": ["test"],
            "shot_summary": "A static test shot.",
            "tags": {
                "scene_type": "Unknown",
                "lighting": "Unknown",
                "time_of_day": "Unknown",
                "weather": "Unknown",
                "crowd_density": "Unknown",
            },
            "generator": {
                "name": "vlm-openai-compatible",
                "model": "test-model",
                "prompt_version": "v1",
                "frame_count": 1,
            },
        },
        "review_status": "unreviewed",
    }


def test_optional_caption_sidecar_loads_without_record_entry(tmp_path):
    root = write_sequence(tmp_path / "with_caption")
    payload = valid_caption_payload(root)
    (root / "caption.json").write_text(json.dumps(payload), encoding="utf-8")
    assert validate_sequence(root)["passed"] is True
    loaded = load_sequence(root)
    assert loaded["caption"]["schema"] == "nav-foundry/sequence-caption-v1"
    assert "caption.json" not in json.loads(
        (root / "record.json").read_text())["files"]


def test_invalid_caption_json_is_rejected(tmp_path):
    root = write_sequence(tmp_path / "bad_caption")
    (root / "caption.json").write_text("{not json", encoding="utf-8")
    report = validate_sequence(root)
    assert report["passed"] is False
    assert any("caption.json" in error for error in report["errors"])


def test_invalid_caption_does_not_block_sequence_loading(tmp_path):
    malformed = write_sequence(tmp_path / "malformed_caption")
    (malformed / "caption.json").write_text("{not json", encoding="utf-8")
    report = validate_sequence(malformed)
    assert report["passed"] is False
    assert any("caption" in error for error in report["errors"])
    assert load_sequence(malformed)["caption"] is None
    invalid = write_sequence(tmp_path / "schema_caption")
    payload = valid_caption_payload(invalid)
    payload["schema"] = "wrong"
    (invalid / "caption.json").write_text(
        json.dumps(payload), encoding="utf-8")
    report = validate_sequence(invalid)
    assert report["passed"] is False
    assert any("caption.schema" in error for error in report["errors"])
    assert load_sequence(invalid)["caption"] is None
