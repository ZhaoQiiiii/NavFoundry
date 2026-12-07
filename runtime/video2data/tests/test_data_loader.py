"""Tests for DataLoader: input parsing, enrichment, and the skip-gate.

The loader never deletes data. It loads every source item (``total_count``),
enriches each with prior delivery data, and decides which items to feed to the
current task (``fetch_all``) vs. skip (``skipped_count``).
"""

import json
from pathlib import Path

import pytest

from video2data.common import DataLoader


def _write_source(items: list[dict], path: Path) -> Path:
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def _write_jsonl(items: list[dict], path: Path) -> Path:
    path.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    return path


def _write_delivery(output: Path, stem: str, data: dict) -> None:
    delivery_dir = output / "output"
    delivery_dir.mkdir(parents=True, exist_ok=True)
    (delivery_dir / f"{stem}.json").write_text(json.dumps(data), encoding="utf-8")


def _write_log(output: Path, stem: str, data: dict) -> None:
    info_dir = output / "log" / "info"
    info_dir.mkdir(parents=True, exist_ok=True)
    (info_dir / f"{stem}.json").write_text(json.dumps(data), encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# Basic loading (regression coverage for retained behavior)
# ═══════════════════════════════════════════════════════════════════════════

class TestLoad:
    def test_load_json_array(self, tmp_path: Path):
        src = _write_source([{"id": 1}, {"id": 2}, {"id": 3}], tmp_path / "in.json")
        loader = DataLoader(src)
        assert loader.total_count == 3
        assert len(loader.fetch_all()) == 3

    def test_load_jsonl(self, tmp_path: Path):
        src = _write_jsonl([{"id": 1}, {"id": 2}], tmp_path / "in.jsonl")
        loader = DataLoader(src)
        assert loader.total_count == 2

    def test_missing_source_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            DataLoader(tmp_path / "nope.json")

    def test_unsupported_suffix_raises(self, tmp_path: Path):
        bad = tmp_path / "in.txt"
        bad.write_text("[]")
        with pytest.raises(ValueError):
            DataLoader(bad)


# ═══════════════════════════════════════════════════════════════════════════
# No output_path → no enrichment, no gating
# ═══════════════════════════════════════════════════════════════════════════

class TestNoOutputPath:
    def test_no_gating_without_output_path(self, tmp_path: Path):
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")
        loader = DataLoader(src)
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1


# ═══════════════════════════════════════════════════════════════════════════
# Enrichment from prior delivery data
# ═══════════════════════════════════════════════════════════════════════════

class TestEnrichment:
    def test_enriches_from_delivery_file(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"video_path": "/d/a.mp4", "segments": [{"start_idx": 0}]})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")

        loader = DataLoader(src, output_path=out)
        items = loader.fetch_all()
        assert items[0]["segments"] == [{"start_idx": 0}]

    def test_delivery_fields_take_precedence(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"video_path": "/d/a.mp4", "type": "fresh"})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a", "type": "stale"}], tmp_path / "in.json")

        loader = DataLoader(src, output_path=out)
        items = loader.fetch_all()
        assert items[0]["type"] == "fresh"

    def test_delivery_overrides_empty_input_field(self, tmp_path: Path):
        # Raw input pre-seeds camera_pose_path="" ; the operator's delivery value must win.
        out = tmp_path / "out"
        _write_delivery(out, "a", {"video_path": "/d/a.mp4", "camera_pose_path": "/abs/camera_pose/a.txt"})
        src = _write_source(
            [{"video_path": "/d/a.mp4", "video_id": "a", "camera_pose_path": ""}],
            tmp_path / "in.json",
        )

        loader = DataLoader(src, output_path=out)
        items = loader.fetch_all()
        assert items[0]["camera_pose_path"] == "/abs/camera_pose/a.txt"


# ═══════════════════════════════════════════════════════════════════════════
# Skip gate
# ═══════════════════════════════════════════════════════════════════════════

class TestSkipGate:
    def test_skips_upstream_invalid(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"video_path": "/d/a.mp4", "is_valid": False})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")

        loader = DataLoader(src, output_path=out, task_name="t", info_section="acquisition_info")
        assert loader.skipped_count == 1
        assert loader.fetch_all() == []
        assert loader.total_count == 1  # still counted as loaded

    def test_skips_already_processed_when_not_overwrite(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_log(out, "a", {"acquisition_info": {"format_convert": {"is_valid": True}}})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")

        loader = DataLoader(
            src, output_path=out, task_name="format_convert",
            info_section="acquisition_info", overwrite=False,
        )
        assert loader.skipped_count == 1
        assert loader.fetch_all() == []

    def test_does_not_skip_already_processed_when_overwrite(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_log(out, "a", {"acquisition_info": {"format_convert": {"is_valid": True}}})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")

        loader = DataLoader(
            src, output_path=out, task_name="format_convert",
            info_section="acquisition_info", overwrite=True,
        )
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1

    def test_overwrite_still_skips_upstream_invalid(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"video_path": "/d/a.mp4", "is_valid": False})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")

        loader = DataLoader(
            src, output_path=out, task_name="format_convert",
            info_section="acquisition_info", overwrite=True,
        )
        assert loader.skipped_count == 1
        assert loader.fetch_all() == []

    def test_no_skip_when_task_not_processed(self, tmp_path: Path):
        out = tmp_path / "out"
        # log has a different task only
        _write_log(out, "a", {"acquisition_info": {"other_task": {"is_valid": True}}})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")

        loader = DataLoader(
            src, output_path=out, task_name="format_convert",
            info_section="acquisition_info", overwrite=False,
        )
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1

    def test_no_task_name_only_rule1_applies(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_log(out, "a", {"acquisition_info": {"format_convert": {"is_valid": True}}})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")

        # task_name omitted → rule 2 cannot apply
        loader = DataLoader(src, output_path=out)
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1

    def test_gate_keyed_by_video_id(self, tmp_path: Path):
        # delivery file written under the md5 key; gate must read the same key.
        out = tmp_path / "out"
        _write_delivery(out, "md5xyz", {"video_path": "/d/a.mp4", "is_valid": False})
        src = _write_source(
            [{"video_path": "/d/a.mp4", "video_id": "md5xyz"}], tmp_path / "in.json"
        )

        loader = DataLoader(src, output_path=out, task_name="t", info_section="acquisition_info")
        assert loader.skipped_count == 1
        assert loader.fetch_all() == []

    def test_corrupt_files_treated_as_unprocessed(self, tmp_path: Path):
        out = tmp_path / "out"
        (out / "output").mkdir(parents=True)
        (out / "output" / "a.json").write_text("{ not json")
        (out / "log" / "info").mkdir(parents=True)
        (out / "log" / "info" / "a.json").write_text("{ not json")
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")

        loader = DataLoader(
            src, output_path=out, task_name="format_convert",
            info_section="acquisition_info",
        )
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1


# ═══════════════════════════════════════════════════════════════════════════
# Counting semantics
# ═══════════════════════════════════════════════════════════════════════════

class TestCounts:
    def test_total_counts_all_loaded_skipped_separate(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "b", {"video_path": "/d/b.mp4", "is_valid": False})
        src = _write_source(
            [
                {"video_path": "/d/a.mp4", "video_id": "a"},
                {"video_path": "/d/b.mp4", "video_id": "b"},
                {"video_path": "/d/c.mp4", "video_id": "c"},
            ],
            tmp_path / "in.json",
        )

        loader = DataLoader(src, output_path=out, task_name="t", info_section="acquisition_info")
        assert loader.total_count == 3
        assert loader.skipped_count == 1
        assert len(loader.fetch_all()) == 2


class TestRule0Rerun:
    """Rule 0: re-queue items the *current* task marked invalid last run."""

    def test_rerun_when_current_task_marked_invalid(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"video_path": "/d/a.mp4", "is_valid": False})
        _write_log(out, "a", {"acquisition_info": {
            "format_convert": {"is_valid": False, "invalid_reason": "boom"}}})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")
        loader = DataLoader(src, output_path=out, task_name="format_convert",
                            info_section="acquisition_info")
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1

    def test_upstream_invalid_skipped_when_no_own_record(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"video_path": "/d/a.mp4", "is_valid": False})
        _write_log(out, "a", {"acquisition_info": {"other_task": {"is_valid": False}}})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")
        loader = DataLoader(src, output_path=out, task_name="format_convert",
                            info_section="acquisition_info")
        assert loader.skipped_count == 1
        assert loader.fetch_all() == []

    def test_section_without_is_valid_treated_as_processed(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_log(out, "a", {"acquisition_info": {"format_convert": {"invalid_reason": "x"}}})
        src = _write_source([{"video_path": "/d/a.mp4", "video_id": "a"}], tmp_path / "in.json")
        loader = DataLoader(src, output_path=out, task_name="format_convert",
                            info_section="acquisition_info", overwrite=False)
        assert loader.skipped_count == 1
