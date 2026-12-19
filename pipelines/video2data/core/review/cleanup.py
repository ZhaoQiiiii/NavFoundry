"""Apply review decisions to a minimal sequence dataset package on disk."""

import json
import re
import shutil
from pathlib import Path

from video2data.core.shared.utils.json_script import json_for_script
from video2data.core.shared.contracts.sequence_bundle import (
    SEQUENCE_INDEX_PATH,
    SEQUENCE_REVIEW_PAGE_FILENAME,
    validate_sequence_index,
)
from video2data.core.shared.storage.local import (
    atomic_bytes,
    atomic_json,
    read_json,
    safe_child,
)
from shared.sequence_export import record_reviews

REVIEW_DATA_PATTERN = re.compile(
    r'(<script id="review-data" type="application/json">)(.*?)(</script>)',
    re.S)


def load_dataset_index(dataset_dir):
    dataset_dir = Path(dataset_dir)
    index_path = safe_child(dataset_dir, SEQUENCE_INDEX_PATH)
    if not index_path.is_file():
        raise ValueError("dataset_index_missing")
    index = read_json(index_path)
    validate_sequence_index(index)
    return index


def validate_source_decisions(index, video_id, decisions):
    source_ids = {source["video_id"] for source in index["sources"]}
    if video_id not in source_ids:
        raise ValueError("unknown_source_video")
    rows = [row for row in index["sequences"]
            if row["video_id"] == video_id]
    if not rows:
        raise ValueError("source_has_no_sequences")
    sequence_ids = {row["sequence_id"] for row in rows}
    by_sequence = {}
    for item in decisions:
        if not isinstance(item, dict):
            raise ValueError("invalid_review_decision")
        if item.get("video_id") != video_id:
            continue
        sequence_id = item.get("sequence_id")
        decision = item.get("decision")
        if not isinstance(sequence_id, str) or sequence_id not in sequence_ids:
            raise ValueError("unknown_sequence_id")
        if decision not in {"keep", "reject", "pending"}:
            raise ValueError("invalid_review_decision")
        by_sequence[sequence_id] = decision
    resolved = {}
    for row in rows:
        decision = by_sequence.get(row["sequence_id"])
        if decision not in {"keep", "reject"}:
            raise ValueError("unresolved_sequences")
        resolved[row["sequence_id"]] = decision
    return rows, resolved


def update_review_page(dataset_dir, removed_sequence_ids):
    """Update the embedded review page after rejected sequences are removed."""
    page_path = Path(dataset_dir) / SEQUENCE_REVIEW_PAGE_FILENAME
    if not page_path.is_file():
        raise ValueError("review_page_missing")
    text = page_path.read_text(encoding="utf-8")
    match = REVIEW_DATA_PATTERN.search(text)
    if match is None:
        raise ValueError("review_page_data_missing")
    try:
        payload = json.loads(match.group(2))
    except json.JSONDecodeError as error:
        raise ValueError("review_page_data_invalid") from error
    removed = set(removed_sequence_ids)
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"),
                                                       list):
        raise ValueError("review_page_data_invalid")
    for source in payload["sources"]:
        if not isinstance(source, dict) or not isinstance(
                source.get("sequences"), list):
            raise ValueError("review_page_data_invalid")
        source["sequences"] = [
            sequence for sequence in source["sequences"]
            if isinstance(sequence, dict)
            and sequence.get("sequence_id") not in removed
        ]
    replacement = (match.group(1) + json_for_script(payload) + match.group(3))
    updated = text[:match.start()] + replacement + text[match.end():]
    atomic_bytes(page_path, updated.encode("utf-8"))


def apply_review_decisions(dataset_dir, video_id, decisions):
    """Delete rejected sequences for one source and update index/review page."""
    dataset_dir = Path(dataset_dir).resolve()
    if not dataset_dir.is_dir():
        raise ValueError("dataset_directory_missing")
    index = load_dataset_index(dataset_dir)
    rows, resolved = validate_source_decisions(index, video_id, decisions)
    rejected = [row for row in rows
                if resolved[row["sequence_id"]] == "reject"]
    rejected_ids = [row["sequence_id"] for row in rejected]
    if not rejected:
        record_reviews(
            dataset_dir, dataset_id=index["dataset_id"], source_id=video_id,
            decisions=decisions)
        return {"removed_sequences": [], "remaining_sequences":
                index["counts"]["sequences"], "counts": dict(index["counts"])}

    targets = []
    for row in rejected:
        directory = safe_child(dataset_dir, row["relative_path"])
        if not directory.is_dir():
            raise ValueError("sequence_directory_missing: "
                             + row["sequence_id"])
        targets.append((row, directory))
    for row, directory in targets:
        shutil.rmtree(directory)

    rejected_paths = {row["relative_path"] for row in rejected}
    rejected_id_set = set(rejected_ids)
    kept = [row for row in index["sequences"]
            if row["sequence_id"] not in rejected_id_set]
    index["sequences"] = kept
    index["counts"] = {
        "sources": len(index["sources"]),
        "sequences": len(kept),
        "frames": sum(row["frames"] for row in kept),
    }
    validate_sequence_index(index)
    atomic_json(dataset_dir / SEQUENCE_INDEX_PATH, index)

    source_directories = {
        str(Path(relative).parent) for relative in rejected_paths
    }
    remaining_paths = {row["relative_path"] for row in kept}
    for relative in sorted(source_directories):
        if any(path.startswith(relative + "/") for path in remaining_paths):
            continue
        directory = safe_child(dataset_dir, relative)
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    update_review_page(dataset_dir, rejected_ids)
    record_reviews(
        dataset_dir, dataset_id=index["dataset_id"], source_id=video_id,
        decisions=decisions)
    return {"removed_sequences": rejected_ids,
            "remaining_sequences": index["counts"]["sequences"],
            "counts": dict(index["counts"])}
