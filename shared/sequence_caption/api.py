"""Dataset-level caption generation and validation API."""

import json
from pathlib import Path

from shared.sequence_reader import discover_sequences

from .motion import generate_motion_caption
from .schema import (
    CAPTION_FILENAME,
    load_caption,
    validate_caption,
)
from .vlm import annotate_with_vlm, load_valid_existing_caption


def sequence_id_for(directory):
    directory = Path(directory)
    try:
        record = json.loads(
            (directory / "record.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    if isinstance(record, dict):
        sequence_id = record.get("sequence_id")
        if isinstance(sequence_id, str) and sequence_id.strip():
            return sequence_id
    return directory.name


def existing_caption_satisfies(directory):
    loaded = load_valid_existing_caption(directory)
    return (loaded is not None
            and loaded.get("caption_type") == "trajectory_motion_with_semantic"
            and loaded.get("semantic") is not None)


def generate_sequence_caption(sequence_dir, *, motion_options=None,
                              vlm_config=None, transport=None, force=False):
    """Run motion + VLM semantic caption generation for one sequence."""
    if vlm_config is None:
        raise ValueError("vlm_config_required")
    sequence_dir = Path(sequence_dir)
    existing = None
    if force:
        existing = generate_motion_caption(
            sequence_dir, options=motion_options)
    elif motion_options is not None:
        if load_valid_existing_caption(sequence_dir) is None:
            existing = generate_motion_caption(
                sequence_dir, options=motion_options)
    return annotate_with_vlm(
        sequence_dir, config=vlm_config, transport=transport,
        existing=existing)


def generate_dataset_captions(dataset_dir, *, motion_options=None,
                              vlm_config=None, transport=None, force=False):
    """Generate full captions for every sequence, isolating per-sequence failures."""
    if vlm_config is None:
        raise ValueError("vlm_config_required")
    directories = discover_sequences(Path(dataset_dir))
    rows = []
    for directory in directories:
        sequence_id = sequence_id_for(directory)
        try:
            if not force and existing_caption_satisfies(directory):
                rows.append({
                    "sequence_id": sequence_id,
                    "directory": str(directory),
                    "status": "skipped",
                    "error": None,
                })
                continue
            generate_sequence_caption(
                directory, motion_options=motion_options,
                vlm_config=vlm_config, transport=transport, force=force)
            rows.append({
                "sequence_id": sequence_id,
                "directory": str(directory),
                "status": "generated",
                "error": None,
            })
        except Exception as exc:
            rows.append({
                "sequence_id": sequence_id,
                "directory": str(directory),
                "status": "failed",
                "error": str(exc),
            })
    return rows


def validate_sequence_directories(directories):
    errors = []
    checked = 0
    for directory in directories:
        directory = Path(directory)
        sequence_id = sequence_id_for(directory)
        checked += 1
        caption_path = directory / CAPTION_FILENAME
        if not caption_path.exists():
            errors.append("%s: missing caption.json" % sequence_id)
            continue
        try:
            payload = load_caption(directory)
        except ValueError as exc:
            errors.append("%s: %s" % (sequence_id, exc))
            continue
        if payload is None:
            errors.append("%s: missing caption.json" % sequence_id)
            continue
        report = validate_caption(payload, sequence_dir=directory)
        for error in report["errors"]:
            errors.append("%s: %s" % (sequence_id, error))
    return {"passed": not errors, "checked": checked, "errors": errors}


def validate_dataset_captions(dataset_dir):
    """Validate every sequence caption.json in a dataset."""
    directories = discover_sequences(Path(dataset_dir))
    return validate_sequence_directories(directories)
