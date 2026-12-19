import json

import pytest

from shared.sequence_export import (
    REVIEWS_FILENAME,
    REVIEWS_SCHEMA,
    load_reviews,
    record_reviews,
)


def test_record_and_load_reviews_roundtrip(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    record_reviews(
        dataset, dataset_id="dataset_a", source_id="video_sha",
        decisions=[
            {"video_id": "video_sha", "sequence_id": "seq_1",
             "decision": "reject", "reviewer": "alice",
             "comment": "blurry"},
            {"video_id": "video_sha", "sequence_id": "seq_2",
             "decision": "keep"},
            {"video_id": "other_source", "sequence_id": "seq_3",
             "decision": "keep"},
        ])
    assert REVIEWS_FILENAME == "reviews.json"
    assert REVIEWS_SCHEMA == "nav-foundry/sequence-reviews"
    payload = load_reviews(dataset)
    assert payload["schema"] == REVIEWS_SCHEMA
    assert payload["dataset_id"] == "dataset_a"
    assert set(payload["reviews"]) == {"seq_1", "seq_2"}
    rejected = payload["reviews"]["seq_1"]
    assert rejected["source_id"] == "video_sha"
    assert rejected["status"] == "reject"
    assert rejected["reviewer"] == "alice"
    assert rejected["comment"] == "blurry"
    assert rejected["updated_at"]
    kept = payload["reviews"]["seq_2"]
    assert kept["status"] == "keep"
    assert kept["reviewer"] == ""
    assert kept["comment"] == ""
    assert not (dataset / (REVIEWS_FILENAME + ".tmp")).exists()


def test_record_reviews_merges_sources_and_updates_existing(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    record_reviews(
        dataset, dataset_id="dataset_a", source_id="source_1",
        decisions=[{"video_id": "source_1", "sequence_id": "seq_1",
                    "decision": "keep"}])
    record_reviews(
        dataset, dataset_id="dataset_a", source_id="source_2",
        decisions=[
            {"video_id": "source_2", "sequence_id": "seq_2",
             "decision": "reject"},
            {"video_id": "source_2", "sequence_id": "seq_1",
             "decision": "reject", "comment": "updated"},
        ])
    payload = load_reviews(dataset)
    assert payload["reviews"]["seq_1"]["status"] == "reject"
    assert payload["reviews"]["seq_1"]["source_id"] == "source_2"
    assert payload["reviews"]["seq_1"]["comment"] == "updated"
    assert payload["reviews"]["seq_2"]["status"] == "reject"


def test_record_reviews_rejects_mismatched_dataset_and_bad_input(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    record_reviews(
        dataset, dataset_id="dataset_a", source_id="source_1",
        decisions=[{"video_id": "source_1", "sequence_id": "seq_1",
                    "decision": "keep"}])
    before = (dataset / REVIEWS_FILENAME).read_bytes()
    with pytest.raises(ValueError, match="reviews_dataset_mismatch"):
        record_reviews(
            dataset, dataset_id="dataset_b", source_id="source_1",
            decisions=[])
    with pytest.raises(ValueError, match="invalid_review_status"):
        record_reviews(
            dataset, dataset_id="dataset_a", source_id="source_1",
            decisions=[{"video_id": "source_1", "sequence_id": "seq_1",
                        "decision": "maybe"}])
    assert (dataset / REVIEWS_FILENAME).read_bytes() == before


def test_load_reviews_returns_none_when_absent_and_rejects_invalid(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    assert load_reviews(dataset) is None
    path = dataset / REVIEWS_FILENAME
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="reviews_invalid"):
        load_reviews(dataset)
    path.write_text(json.dumps({
        "schema": "wrong", "dataset_id": "d", "updated_at": "t",
        "reviews": {},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="reviews_invalid"):
        load_reviews(dataset)
