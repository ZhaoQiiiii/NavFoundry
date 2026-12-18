import json
from pathlib import Path

import numpy as np
import pytest

from shared.sequence_reader import (
    SequenceDataset,
    discover_sequences,
    load_sequence_dataset,
)
from shared.sequence_reader.tests.test_reader import write_sequence
from shared.sequence_export import build_index


def make_dataset(root):
    video = write_sequence(
        root / ("video_" + "a" * 64) / ("sequence_" + "a" * 24), rgb=True)
    scene = write_sequence(
        root / "scene_a" / "g001_t001", rgb=False)
    record_path = scene / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["sequence_id"] = "g001_t001"
    record["producer"] = "scene2data"
    record["group_id"] = "1"
    record["target_index"] = 1
    record_path.write_text(json.dumps(record), encoding="utf-8")
    failed = write_sequence(root / "scene_a" / "g001_t002")
    failed_record = failed / "record.json"
    payload = json.loads(failed_record.read_text(encoding="utf-8"))
    payload["status"] = "failed"
    failed_record.write_text(json.dumps(payload), encoding="utf-8")
    other = root / "scene_a" / "legacy"
    other.mkdir()
    (other / "record.json").write_text(
        json.dumps({"schema": "other/sample", "status": "ok"}),
        encoding="utf-8")
    return root, video, scene


def test_discover_sequences_ignores_unpublished_and_other_schemas(tmp_path):
    root, video, scene = make_dataset(tmp_path / "dataset")
    sequences = discover_sequences(root)
    assert sequences == sorted([video, scene], key=lambda path: path.relative_to(root).as_posix())
    assert len(load_sequence_dataset(root)) == 2


def test_loader_returns_unified_numpy_views(tmp_path):
    root, _video, _scene = make_dataset(tmp_path / "dataset")
    dataset = SequenceDataset(root)
    expected_keys = {
        "sequence_id", "directory", "depth", "depth_valid", "timestamps",
        "p", "q", "v", "a", "j", "intrinsics", "rgb", "meta", "record",
        "caption",
    }
    items = {item["sequence_id"]: item for item in dataset}
    assert set(items) == {"sequence_a", "g001_t001"}
    for item in items.values():
        assert set(item) == expected_keys
        assert item["depth"].dtype == np.float32
        assert item["depth_valid"].dtype == bool
        assert item["depth_valid"].shape == item["depth"].shape
        assert item["timestamps"].dtype == np.float64
        assert item["p"].dtype == np.float64
        assert item["q"].dtype == np.float64
        assert item["v"].dtype == np.float64
        assert item["intrinsics"] is None
        assert item["record"]["schema"] == "sequence"
        assert item["caption"] is None
    assert items["sequence_a"]["rgb"] is not None
    assert items["g001_t001"]["rgb"] is None
    assert items["g001_t001"]["depth"].shape == items["sequence_a"]["depth"].shape


def test_loader_can_skip_rgb_and_supports_negative_index(tmp_path):
    root, _video, _scene = make_dataset(tmp_path / "dataset")
    dataset = load_sequence_dataset(root, load_rgb=False)
    assert len(dataset) == 2
    assert all(item["rgb"] is None for item in dataset)
    assert dataset[-1]["sequence_id"] == dataset[len(dataset) - 1]["sequence_id"]
    with pytest.raises(IndexError):
        dataset[2]


def test_invalid_published_sequence_raises_on_access(tmp_path):
    root = tmp_path / "dataset"
    broken = root / "broken"
    broken.mkdir(parents=True)
    (broken / "record.json").write_text(json.dumps({
        "schema": "sequence",
        "status": "ok",
    }), encoding="utf-8")
    dataset = load_sequence_dataset(root)
    assert len(dataset) == 1
    with pytest.raises(ValueError, match="invalid sequence"):
        dataset[0]


def test_missing_root_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        load_sequence_dataset(tmp_path / "missing")


def test_loader_prefers_manifest_and_ignores_duplicate_scene_records(tmp_path):
    root = tmp_path / "batch"
    artifact = write_sequence(
        root / "artifacts" / "scene_key" / "1" / "1",
        frames=2, sequence_id="g001_t001")
    duplicate = write_sequence(
        root / "scenes" / "scene_key" / "groups" / "1",
        frames=2, sequence_id="g001_t001")
    index = build_index(
        producer="scene2data",
        dataset_id="batch",
        sources=[{"source_id": "scene_key", "name": "scene_a"}],
        sequences=[{
            "sequence_id": "scene_key/g001_t001",
            "record_sequence_id": "g001_t001",
            "source_id": "scene_key",
            "relative_path": "artifacts/scene_key/1/1",
            "frames": 2,
            "record_color": False,
        }],
    )
    (root / "dataset.json").write_text(
        json.dumps(index), encoding="utf-8")
    assert discover_sequences(root) == [artifact]
    assert len(load_sequence_dataset(root)) == 1
    assert duplicate.is_dir()


def test_loader_rejects_invalid_manifest_relative_path(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "dataset.json").write_text(json.dumps({
        "schema": "sequence",
        "sequences": [{"relative_path": "../escape"}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        discover_sequences(root)
