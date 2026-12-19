"""Dataset-level review decisions stored in ``<dataset>/reviews.json``."""

import json
import os
import time
from pathlib import Path

REVIEWS_FILENAME = "reviews.json"
REVIEWS_SCHEMA = "nav-foundry/sequence-reviews"
REVIEW_STATUSES = ("pending", "keep", "reject")

REVIEWS_TOP_LEVEL_KEYS = {"schema", "dataset_id", "updated_at", "reviews"}
REVIEW_ENTRY_KEYS = {
    "source_id", "status", "reviewer", "comment", "updated_at",
}


def reject_json_constant(value):
    raise ValueError("non-finite JSON constant %s" % value)


def is_nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def validate_reviews(payload):
    """Raise ``ValueError`` when a reviews payload violates the contract."""
    if not isinstance(payload, dict):
        raise ValueError("reviews_invalid: payload must be an object")
    if set(payload) != REVIEWS_TOP_LEVEL_KEYS:
        raise ValueError(
            "reviews_invalid: top-level keys must be %s"
            % ", ".join(sorted(REVIEWS_TOP_LEVEL_KEYS)))
    if payload.get("schema") != REVIEWS_SCHEMA:
        raise ValueError(
            "reviews_invalid: schema must be %r" % REVIEWS_SCHEMA)
    if not is_nonempty_string(payload.get("dataset_id")):
        raise ValueError("reviews_invalid: dataset_id must be a non-empty string")
    if not is_nonempty_string(payload.get("updated_at")):
        raise ValueError("reviews_invalid: updated_at must be a non-empty string")
    reviews = payload.get("reviews")
    if not isinstance(reviews, dict):
        raise ValueError("reviews_invalid: reviews must be an object")
    for sequence_id, entry in reviews.items():
        if not is_nonempty_string(sequence_id):
            raise ValueError(
                "reviews_invalid: sequence_id must be a non-empty string")
        if not isinstance(entry, dict) or set(entry) != REVIEW_ENTRY_KEYS:
            raise ValueError(
                "reviews_invalid: entry %s must have keys %s"
                % (sequence_id, ", ".join(sorted(REVIEW_ENTRY_KEYS))))
        if not is_nonempty_string(entry.get("source_id")):
            raise ValueError(
                "reviews_invalid: %s.source_id must be a non-empty string"
                % sequence_id)
        if entry.get("status") not in REVIEW_STATUSES:
            raise ValueError(
                "reviews_invalid: %s.status must be one of %s"
                % (sequence_id, ", ".join(REVIEW_STATUSES)))
        for key in ("reviewer", "comment"):
            if not isinstance(entry.get(key), str):
                raise ValueError(
                    "reviews_invalid: %s.%s must be a string"
                    % (sequence_id, key))
        if not is_nonempty_string(entry.get("updated_at")):
            raise ValueError(
                "reviews_invalid: %s.updated_at must be a non-empty string"
                % sequence_id)
    return payload


def load_reviews(dataset_dir):
    """Return the dataset review payload, or None when reviews.json is absent."""
    path = Path(dataset_dir) / REVIEWS_FILENAME
    if not path.exists():
        return None
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_json_constant)
    except (OSError, ValueError) as exc:
        raise ValueError("reviews_invalid: %s" % exc) from exc
    return validate_reviews(payload)


def record_reviews(dataset_dir, *, dataset_id, source_id, decisions,
                   recorded_at=None):
    """Merge resolved review decisions into the dataset-level reviews.json."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise ValueError("dataset_directory_missing")
    if not is_nonempty_string(dataset_id):
        raise ValueError("reviews_invalid: dataset_id must be a non-empty string")
    if not is_nonempty_string(source_id):
        raise ValueError("reviews_invalid: source_id must be a non-empty string")
    existing = load_reviews(dataset_dir)
    if existing is not None and existing["dataset_id"] != dataset_id:
        raise ValueError("reviews_dataset_mismatch")
    timestamp = (recorded_at if recorded_at is not None
                 else time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if not is_nonempty_string(timestamp):
        raise ValueError("reviews_invalid: updated_at must be a non-empty string")
    reviews = dict(existing["reviews"]) if existing is not None else {}
    for item in decisions:
        if not isinstance(item, dict):
            raise ValueError("invalid_review_decision")
        item_source = item.get("source_id", item.get("video_id"))
        if item_source != source_id:
            continue
        sequence_id = item.get("sequence_id")
        if not is_nonempty_string(sequence_id):
            raise ValueError("invalid_sequence_id")
        status = item.get("decision", item.get("status"))
        if status not in REVIEW_STATUSES:
            raise ValueError("invalid_review_status")
        reviewer = item.get("reviewer", "")
        comment = item.get("comment", "")
        if not isinstance(reviewer, str) or not isinstance(comment, str):
            raise ValueError("invalid_review_decision")
        reviews[sequence_id] = {
            "source_id": source_id,
            "status": status,
            "reviewer": reviewer,
            "comment": comment,
            "updated_at": timestamp,
        }
    payload = {
        "schema": REVIEWS_SCHEMA,
        "dataset_id": dataset_id,
        "updated_at": timestamp,
        "reviews": reviews,
    }
    validate_reviews(payload)
    path = dataset_dir / REVIEWS_FILENAME
    temp_path = dataset_dir / (REVIEWS_FILENAME + ".tmp")
    text = json.dumps(
        payload, ensure_ascii=False, indent=2, sort_keys=True,
        allow_nan=False) + "\n"
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    except BaseException:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return payload
