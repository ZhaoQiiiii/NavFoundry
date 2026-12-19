"""Generate captions per video after ViPE and attach them to the merged dataset."""

import json
import tempfile
from pathlib import Path

from shared.sequence_caption import (
    generate_dataset_captions,
    load_caption,
    validate_caption,
    write_caption,
)
from shared.sequence_reader import discover_sequences
from video2data.core.shared.storage.local import safe_child
from video2data.core.stages.export.review_page import (
    refresh_review_page_captions,
)
from video2data.core.stages.export.sequence_data import write_sequence_data
from video2data.core.stages.export.snapshot import managed_run_snapshot

CAPTION_STATUSES = ("generated", "skipped", "failed")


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


def find_published_caption(output_root, relative_path, sequence_dir):
    """Return a valid caption already published under output_root, if any."""
    root = Path(output_root)
    if not root.is_dir():
        return None
    for dataset_dir in sorted(root.glob("dataset_*")):
        if not dataset_dir.is_dir():
            continue
        try:
            candidate = safe_child(dataset_dir, relative_path)
        except ValueError:
            continue
        if not candidate.is_dir():
            continue
        try:
            payload = load_caption(candidate)
        except ValueError:
            continue
        if payload is None:
            continue
        if not validate_caption(
                payload, sequence_dir=sequence_dir)["passed"]:
            continue
        if (candidate / "record.json").is_file() \
                and not validate_caption(
                    payload, sequence_dir=candidate)["passed"]:
            continue
        return payload
    return None


class PerVideoCaptioner:
    def __init__(self, output_root, export_config, vlm_config, *, force=False):
        self.output_root = Path(output_root)
        self.export_config = dict(export_config or {})
        self.vlm_config = vlm_config
        self.force = bool(force)
        self.captions = {}
        self.rows = []

    def _video_id(self, row):
        source = row.get("source") if isinstance(row, dict) else None
        if isinstance(source, dict) and isinstance(source.get("sha256"), str):
            return source["sha256"]
        return None

    def _source_for(self, workflow, row):
        sample_id = row.get("sample_id")
        for source in workflow.config.get("inputs") or []:
            if isinstance(source, dict) and source.get("sample_id") == sample_id:
                copied = dict(source)
                if not copied.get("aliases"):
                    copied["aliases"] = [copied.get("path")]
                return copied
        raise ValueError("source_for_sample_missing")

    def _store_row(self, video_id, sequence_id, status, error=None):
        row = {
            "video_id": video_id,
            "sequence_id": sequence_id,
            "status": status,
            "error": error,
        }
        if sequence_id:
            for index, existing in enumerate(self.rows):
                if (existing.get("video_id") == video_id
                        and existing.get("sequence_id") == sequence_id):
                    self.rows[index] = row
                    return
        self.rows.append(row)

    def on_video_complete(self, workflow, row):
        video_id = self._video_id(row)
        try:
            if not isinstance(row, dict):
                return
            vipe = row.get("vipe") or {}
            if vipe.get("execution") != "succeeded":
                return
            source = self._source_for(workflow, row)
            snapshot = managed_run_snapshot(
                workflow, None, self.export_config,
                rows=[row], sources=[source])
            clips = snapshot.get("clips") or []
            if not clips:
                return
            with tempfile.TemporaryDirectory(
                    prefix="nav-foundry-caption-") as tmp:
                temp_root = Path(tmp)
                write_sequence_data(
                    temp_root, snapshot.get("sources") or [],
                    clips, self.export_config)
                directories = discover_sequences(temp_root)
                if not self.force:
                    for directory in directories:
                        relative_path = directory.relative_to(
                            temp_root).as_posix()
                        published = find_published_caption(
                            self.output_root, relative_path, directory)
                        if published is not None:
                            write_caption(directory, published)
                generated_rows = generate_dataset_captions(
                    temp_root, vlm_config=self.vlm_config,
                    force=self.force)
                by_id = {
                    sequence_id_for(directory): directory
                    for directory in directories
                }
                for generated in generated_rows or []:
                    if not isinstance(generated, dict):
                        continue
                    sequence_id = generated.get("sequence_id")
                    status = generated.get("status")
                    if status == "failed":
                        self._store_row(
                            video_id, sequence_id, "failed",
                            generated.get("error"))
                        continue
                    directory = by_id.get(sequence_id)
                    if directory is None \
                            and isinstance(generated.get("directory"), str):
                        directory = Path(generated["directory"])
                    if directory is None:
                        self._store_row(
                            video_id, sequence_id, "failed",
                            "caption_directory_missing")
                        continue
                    try:
                        payload = load_caption(directory)
                    except ValueError as exc:
                        self._store_row(
                            video_id, sequence_id, "failed", str(exc))
                        continue
                    if payload is None:
                        self._store_row(
                            video_id, sequence_id, "failed",
                            "caption_missing")
                        continue
                    if status not in ("generated", "skipped"):
                        status = "generated"
                    self.captions[sequence_id] = payload
                    self._store_row(video_id, sequence_id, status, None)
        except Exception as exc:
            self._store_row(
                video_id, "", "failed", str(exc) or type(exc).__name__)

    def _counts(self):
        return {
            status: sum(1 for row in self.rows
                        if row.get("status") == status)
            for status in CAPTION_STATUSES
        }

    def finalize(self, export_result):
        dataset_dir = Path(export_result["dataset_dir"])
        index = json.loads(
            (dataset_dir / "dataset.json").read_text(encoding="utf-8"))
        relative_by_id = {}
        for sequence in index.get("sequences") or []:
            if not isinstance(sequence, dict):
                continue
            sequence_id = sequence.get("sequence_id")
            relative_path = sequence.get("relative_path")
            if isinstance(sequence_id, str) \
                    and isinstance(relative_path, str):
                relative_by_id[sequence_id] = relative_path
        for sequence_id, payload in list(self.captions.items()):
            relative_path = relative_by_id.get(sequence_id)
            if relative_path is None:
                continue
            row = next(
                (item for item in self.rows
                 if item.get("sequence_id") == sequence_id), {})
            video_id = row.get("video_id")
            try:
                directory = safe_child(dataset_dir, relative_path)
                write_caption(directory, payload)
            except Exception as exc:
                self._store_row(
                    video_id, sequence_id, "failed",
                    str(exc) or type(exc).__name__)
        refresh_review_page_captions(dataset_dir)
        return {
            "counts": self._counts(),
            "rows": [dict(row) for row in self.rows],
        }
