import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from shared.sequence_export import (
    DATASET_INDEX_FILENAME,
    DATASET_INDEX_SCHEMA,
    build_index,
    load_index,
    validate_dataset,
    validate_index,
    write_index_atomic,
)

SEQUENCE_SCHEMA = "sequence"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_sequence(root, *, frames=2, rgb=False, sequence_id=None):
    root = Path(root)
    root.mkdir(parents=True)
    depth = np.full((frames, 2, 2), 2.0, dtype=np.float32)
    np.save(root / "depth.npy", depth)
    np.save(root / "timestamps.npy",
            np.arange(frames, dtype=np.float64) * 0.1)
    p = np.zeros((frames, 3), dtype=np.float64)
    p[:, 0] = np.arange(frames, dtype=np.float64) * 0.1
    q = np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)).astype(np.float64)
    trajectory = {
        "p": p,
        "q": q,
        "v": np.zeros((frames, 3), dtype=np.float64),
        "a": np.zeros((frames, 3), dtype=np.float64),
        "j": np.zeros((frames, 3), dtype=np.float64),
    }
    np.savez(root / "trajectory.npz", **trajectory)
    meta = {
        "depth_scale_m": 1.0,
        "depth_invalid_value": "nan",
        "timestamps_unit": "seconds",
        "time_sampling": "uniform",
        "fps": 10.0,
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
            "p": "simulator",
            "q": "simulator",
            "v": "simulator",
            "a": "simulator",
            "j": "simulator",
        },
        "world_from_sequence": np.eye(4).tolist(),
        "camera": {
            "width": 2,
            "height": 2,
            "intrinsics_source": "unavailable",
            "body_extrinsics": None,
        },
    }
    if rgb:
        np.save(root / "rgb.npy",
                np.full((frames, 2, 2, 3), 128, dtype=np.uint8))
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
        "producer": "scene2data",
        "sequence_id": sequence_id or root.name,
        "coordinate_domain": "domain-1",
        "frames": frames,
        "record_color": bool(rgb),
        "exit_code": 0,
        "files": files,
    }
    (root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return root


def index_payload(tmp_path, **overrides):
    sequence_dir = tmp_path / "scene_a" / "g001_t001"
    write_sequence(sequence_dir, frames=2, sequence_id="g001_t001")
    payload = build_index(
        producer="scene2data",
        dataset_id="InteriorGS",
        sources=[{"source_id": "scene_a", "name": "scene_a"}],
        sequences=[{
            "sequence_id": "g001_t001",
            "source_id": "scene_a",
            "relative_path": "scene_a/g001_t001",
            "frames": 2,
            "record_color": False,
        }],
    )
    payload.update(overrides)
    return payload, sequence_dir


def test_build_index_computes_counts_and_validates(tmp_path):
    index = build_index(
        producer="scene2data",
        dataset_id="InteriorGS",
        sources=[{"source_id": "scene_a", "name": "scene_a"}],
        sequences=[{
            "sequence_id": "g001_t001",
            "source_id": "scene_a",
            "relative_path": "scene_a/g001_t001",
            "frames": 2,
            "record_color": False,
        }],
    )
    assert index["schema"] == "sequence"
    assert index["producer"] == "scene2data"
    assert index["dataset_id"] == "InteriorGS"
    assert index["counts"] == {"sources": 1, "sequences": 1, "frames": 2}
    assert index["generated_at"]

    # Write a real sequence payload under the declared path before root checks.
    write_sequence(tmp_path / "scene_a" / "g001_t001",
                   frames=2, sequence_id="g001_t001")
    validate_index(index, root=tmp_path)
    assert write_index_atomic(tmp_path, index) == tmp_path / "dataset.json"
    assert not (tmp_path / "dataset.json.tmp").exists()
    assert validate_dataset(tmp_path) == {
        "passed": True, "errors": [],
        "counts": {"sources": 1, "sequences": 1, "frames": 2}}


def test_build_index_copies_inputs_and_rejects_invalid(tmp_path):
    sources = [{"source_id": "scene_a", "name": "scene_a"}]
    sequences = [{
        "sequence_id": "seq_a", "source_id": "scene_a",
        "relative_path": "scene_a/seq_a", "frames": 2,
        "record_color": False,
    }]
    index = build_index(producer="scene2data", dataset_id="ds",
                        sources=sources, sequences=sequences,
                        generated_at="2026-12-18T00:00:00+0000")
    sources[0]["name"] = "mutated"
    sequences[0]["frames"] = 99
    assert index["generated_at"] == "2026-12-18T00:00:00+0000"
    assert index["sources"][0]["name"] == "scene_a"
    assert index["sequences"][0]["frames"] == 2

    with pytest.raises(ValueError, match="sequence_index_invalid"):
        build_index(producer="unknown", dataset_id="ds",
                    sources=[], sequences=[])
    with pytest.raises(ValueError, match="sequence_index_invalid"):
        build_index(producer="scene2data", dataset_id="",
                    sources=[], sequences=[])


def test_duplicate_source_sequence_and_path_are_rejected(tmp_path):
    payload, _ = index_payload(tmp_path)
    duplicate_source = json.loads(json.dumps(payload))
    duplicate_source["sources"].append({"source_id": "scene_a"})
    with pytest.raises(ValueError, match="sequence_index_duplicate_source"):
        validate_index(duplicate_source)

    duplicate_sequence = json.loads(json.dumps(payload))
    duplicate_sequence["sequences"].append(dict(payload["sequences"][0]))
    duplicate_sequence["counts"]["sequences"] = 2
    duplicate_sequence["counts"]["frames"] = 4
    with pytest.raises(ValueError, match="sequence_index_duplicate_sequence"):
        validate_index(duplicate_sequence)

    duplicate_path = json.loads(json.dumps(payload))
    duplicate_path["sequences"].append(dict(
        payload["sequences"][0], sequence_id="other"))
    duplicate_path["counts"]["sequences"] = 2
    duplicate_path["counts"]["frames"] = 4
    with pytest.raises(ValueError, match="sequence_index_duplicate_path"):
        validate_index(duplicate_path)


def test_unknown_source_is_rejected(tmp_path):
    payload, _ = index_payload(tmp_path)
    payload["sequences"][0]["source_id"] = "missing"
    with pytest.raises(ValueError, match="sequence_index_unknown_source"):
        validate_index(payload)


@pytest.mark.parametrize("relative_path", [
    "../escape", "/absolute/path", "a\\b", ".", "a/../b", "a//b", ""])
def test_unsafe_relative_paths_are_rejected(tmp_path, relative_path):
    payload, _ = index_payload(tmp_path)
    payload["sequences"][0]["relative_path"] = relative_path
    with pytest.raises(ValueError, match="sequence_index_path_invalid"):
        validate_index(payload)


def test_symlink_component_is_rejected_with_root(tmp_path):
    payload, sequence_dir = index_payload(tmp_path)
    link = tmp_path / "linked_scene"
    link.symlink_to(sequence_dir.parent, target_is_directory=True)
    payload["sequences"][0]["relative_path"] = "linked_scene/g001_t001"
    with pytest.raises(ValueError, match="sequence_index_path_invalid"):
        validate_index(payload, root=tmp_path)


def test_counts_mismatch_is_rejected(tmp_path):
    payload, _ = index_payload(tmp_path)
    for key, value in (("sources", 2), ("sequences", 2), ("frames", 3)):
        broken = json.loads(json.dumps(payload))
        broken["counts"][key] = value
        with pytest.raises(ValueError, match="sequence_index_counts_mismatch"):
            validate_index(broken)


def test_sequence_row_fields_are_validated(tmp_path):
    payload, _ = index_payload(tmp_path)
    for field, value in (("sequence_id", ""), ("frames", 0),
                         ("frames", True), ("record_color", "no"),
                         ("relative_path", 1)):
        broken = json.loads(json.dumps(payload))
        broken["sequences"][0][field] = value
        if field == "frames":
            broken["counts"]["frames"] = value if isinstance(value, int) else 0
        with pytest.raises(ValueError, match="sequence_index_invalid"):
            validate_index(broken)


def test_unknown_top_level_key_and_unsupported_schema_are_rejected(tmp_path):
    payload, _ = index_payload(tmp_path)
    payload["unexpected"] = 1
    with pytest.raises(ValueError, match="sequence_index_invalid"):
        validate_index(payload)

    payload, _ = index_payload(tmp_path / "second")
    payload["schema"] = "nav-foundry/sequence-dataset"
    with pytest.raises(ValueError, match="sequence_index_invalid"):
        validate_index(payload)


def test_extra_producer_fields_are_accepted(tmp_path):
    sequence_dir = tmp_path / "scene_a" / "g001_t001"
    write_sequence(sequence_dir, frames=2, sequence_id="g001_t001")
    payload = build_index(
        producer="scene2data",
        dataset_id="InteriorGS",
        sources=[{"source_id": "scene_a", "name": "scene_a", "custom": 1}],
        sequences=[{
            "sequence_id": "g001_t001",
            "source_id": "scene_a",
            "relative_path": "scene_a/g001_t001",
            "frames": 2,
            "record_color": False,
            "group_id": "1",
            "published": True,
        }],
    )
    validate_index(payload, root=tmp_path)


def test_record_mismatch_and_invalid_sequence_are_rejected(tmp_path):
    payload, sequence_dir = index_payload(tmp_path)
    for field, value in (("sequence_id", "other"),
                         ("frames", 3),
                         ("record_color", True)):
        record_path = sequence_dir / "record.json"
        original = record_path.read_text(encoding="utf-8")
        record = json.loads(original)
        record[field] = value
        record_path.write_text(json.dumps(record), encoding="utf-8")
        try:
            with pytest.raises(
                    ValueError, match="sequence_index_record_mismatch"):
                validate_index(payload, root=tmp_path)
        finally:
            record_path.write_text(original, encoding="utf-8")

    missing = tmp_path / "scene_a" / "g001_t002"
    payload["sequences"].append({
        "sequence_id": "g001_t002", "source_id": "scene_a",
        "relative_path": "scene_a/g001_t002", "frames": 2,
        "record_color": False,
    })
    payload["counts"]["sequences"] = 2
    payload["counts"]["frames"] = 4
    with pytest.raises(ValueError, match="sequence_index_sequence_invalid"):
        validate_index(payload, root=tmp_path)


def test_record_sequence_id_mapping_is_validated(tmp_path):
    sequence_dir = tmp_path / "scene_a" / "g001_t001"
    write_sequence(sequence_dir, frames=2, sequence_id="g001_t001")
    payload = build_index(
        producer="scene2data",
        dataset_id="InteriorGS",
        sources=[{"source_id": "scene_a"}],
        sequences=[{
            "sequence_id": "scene_a/g001_t001",
            "record_sequence_id": "g001_t001",
            "source_id": "scene_a",
            "relative_path": "scene_a/g001_t001",
            "frames": 2,
            "record_color": False,
        }],
    )
    validate_index(payload, root=tmp_path)

    broken = json.loads(json.dumps(payload))
    broken["sequences"][0]["record_sequence_id"] = "other"
    with pytest.raises(ValueError, match="sequence_index_record_mismatch"):
        validate_index(broken, root=tmp_path)

    broken = json.loads(json.dumps(payload))
    broken["sequences"][0]["record_sequence_id"] = ""
    with pytest.raises(ValueError, match="sequence_index_invalid"):
        validate_index(broken)


def test_load_index_rejects_missing_corrupt_and_non_finite_json(tmp_path):
    with pytest.raises(OSError):
        load_index(tmp_path)

    payload, _ = index_payload(tmp_path)
    write_index_atomic(tmp_path, payload)
    loaded = load_index(tmp_path)
    assert loaded == payload

    (tmp_path / "dataset.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="sequence_index_invalid"):
        load_index(tmp_path)

    raw = json.dumps(payload).replace(
        '"frames": 2', '"frames": NaN', 1)
    (tmp_path / "dataset.json").write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="sequence_index_invalid"):
        load_index(tmp_path)


def test_load_index_validates_shape_only(tmp_path):
    payload, _ = index_payload(tmp_path)
    write_index_atomic(tmp_path, payload)
    sequence_dir = tmp_path / "scene_a" / "g001_t001"
    for child in sequence_dir.iterdir():
        child.unlink()
    sequence_dir.rmdir()

    # The writer validated against root before writing; load validates shape
    # only and must not re-read sequence payload files.
    assert load_index(tmp_path)["counts"]["sequences"] == 1


def test_write_index_atomic_validates_before_replacing(tmp_path):
    payload, _ = index_payload(tmp_path)
    write_index_atomic(tmp_path, payload)
    original = (tmp_path / "dataset.json").read_text(encoding="utf-8")

    (tmp_path / "scene_a" / "g001_t001" / "depth.npy").write_bytes(b"broken")
    with pytest.raises(ValueError, match="sequence_index_sequence_invalid"):
        write_index_atomic(tmp_path, payload)
    assert (tmp_path / "dataset.json").read_text(encoding="utf-8") == original
    assert not (tmp_path / "dataset.json.tmp").exists()


def test_validate_dataset_reports_missing_invalid_and_corrupt(tmp_path):
    assert validate_dataset(tmp_path) == {
        "passed": False, "errors": ["dataset_index_missing"], "counts": {}}

    payload, _ = index_payload(tmp_path)
    write_index_atomic(tmp_path, payload)

    corrupt = json.loads((tmp_path / "dataset.json").read_text())
    corrupt["schema"] = "other"
    (tmp_path / "dataset.json").write_text(json.dumps(corrupt))
    report = validate_dataset(tmp_path)
    assert report["passed"] is False
    assert any(error.startswith("sequence_index_invalid")
               for error in report["errors"])

    (tmp_path / "dataset.json").write_text("{broken", encoding="utf-8")
    report = validate_dataset(tmp_path)
    assert report["passed"] is False
    assert any(error.startswith("sequence_index_invalid")
               for error in report["errors"])

    write_index_atomic(tmp_path, payload)
    (tmp_path / "scene_a" / "g001_t001" / "record.json").unlink()
    report = validate_dataset(tmp_path)
    assert report["passed"] is False
    assert report["counts"] == payload["counts"]
    assert any(error.startswith("sequence_index_sequence_invalid")
               for error in report["errors"])


def test_write_index_atomic_requires_existing_root(tmp_path):
    payload, _ = index_payload(tmp_path)
    with pytest.raises(ValueError):
        write_index_atomic(tmp_path / "missing", payload)


def test_constants_match_contract():
    assert DATASET_INDEX_SCHEMA == "sequence"
    assert DATASET_INDEX_FILENAME == "dataset.json"


def test_validate_index_ignores_invalid_optional_caption(tmp_path):
    payload, sequence_dir = index_payload(tmp_path)
    (sequence_dir / "caption.json").write_text("{bad", encoding="utf-8")
    validate_index(payload, root=tmp_path)
