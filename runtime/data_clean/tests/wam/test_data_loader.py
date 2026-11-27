"""Tests for wam DataLoader: episode_id keying, QC gate, skip gate."""

import json
from pathlib import Path

import pytest

from wam_pipeline.common.data_io.data_loader import DataLoader

PASS_TAGS = [{"category": "采检", "tag": "通过"}]


def _link(ep: str) -> str:
    """episode_link whose last 3 segments mirror into the delivery dir."""
    return f"tos://manifold-obs/collect_data/agilex/task/sess/episode_{ep}"


def _rel(ep: str) -> Path:
    return Path("task") / "sess" / f"episode_{ep}"


def _item(ep: str, **extra) -> dict:
    return {"episode_id": ep, "episode_link": _link(ep), **extra}


def _src(items: list[dict], path: Path) -> Path:
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def _srcl(items: list[dict], path: Path) -> Path:
    """Write items as a .jsonl file (one JSON object per line)."""
    path.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    return path


def _write_delivery(out: Path, ep: str, data: dict) -> None:
    d = out / _rel(ep)
    d.mkdir(parents=True, exist_ok=True)
    (d / "episode.json").write_text(json.dumps(data), encoding="utf-8")


def _write_log(out: Path, ep: str, data: dict) -> None:
    d = out / "log" / "info"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{ep}.json").write_text(json.dumps(data), encoding="utf-8")


class TestLoad:
    def test_load_json_array(self, tmp_path: Path):
        src = _src([{"episode_id": "a"}, {"episode_id": "b"}], tmp_path / "in.json")
        loader = DataLoader(src)
        assert loader.total_count == 2
        assert len(loader.fetch_all()) == 2

    def test_missing_source_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            DataLoader(tmp_path / "nope.json")


class TestMultiSource:
    def test_merges_multiple_jsonl_in_order(self, tmp_path: Path):
        s1 = _srcl([{"episode_id": "a"}, {"episode_id": "b"}], tmp_path / "1.jsonl")
        s2 = _srcl([{"episode_id": "c"}], tmp_path / "2.jsonl")
        loader = DataLoader([s1, s2])
        assert loader.total_count == 3
        assert [i["episode_id"] for i in loader.fetch_all()] == ["a", "b", "c"]

    def test_mixed_json_and_jsonl(self, tmp_path: Path):
        s1 = _src([{"episode_id": "a"}], tmp_path / "1.json")
        s2 = _srcl([{"episode_id": "b"}], tmp_path / "2.jsonl")
        loader = DataLoader([s1, s2])
        assert loader.total_count == 2

    def test_dedups_by_episode_id_first_wins(self, tmp_path: Path):
        s1 = _srcl([{"episode_id": "a", "src": 1}, {"episode_id": "b"}], tmp_path / "1.jsonl")
        s2 = _srcl([{"episode_id": "a", "src": 2}, {"episode_id": "c"}], tmp_path / "2.jsonl")
        loader = DataLoader([s1, s2])
        items = loader.fetch_all()
        assert [i["episode_id"] for i in items] == ["a", "b", "c"]
        # first occurrence wins
        assert next(i for i in items if i["episode_id"] == "a")["src"] == 1

    def test_items_without_episode_id_all_kept(self, tmp_path: Path):
        s1 = _srcl([{"id": 1}, {"id": 2}], tmp_path / "1.jsonl")
        s2 = _srcl([{"id": 3}], tmp_path / "2.jsonl")
        loader = DataLoader([s1, s2])
        assert loader.total_count == 3

    def test_single_element_list_equivalent_to_scalar(self, tmp_path: Path):
        s1 = _srcl([{"episode_id": "a"}], tmp_path / "1.jsonl")
        assert DataLoader([s1]).total_count == DataLoader(s1).total_count == 1

    def test_missing_one_source_raises(self, tmp_path: Path):
        s1 = _srcl([{"episode_id": "a"}], tmp_path / "1.jsonl")
        with pytest.raises(FileNotFoundError):
            DataLoader([s1, tmp_path / "nope.jsonl"])

    def test_empty_source_list_raises(self):
        with pytest.raises(ValueError):
            DataLoader([])


class TestQCGate:
    def test_keeps_qc_passed(self, tmp_path: Path):
        src = _src([_item("a", tags=PASS_TAGS)], tmp_path / "in.json")
        loader = DataLoader(src, output_path=tmp_path / "out",
                            task_name="t", info_section="acquisition_info")
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1

    def test_skips_missing_pass_tag(self, tmp_path: Path):
        items = [
            {"episode_id": "a", "tags": [{"category": "采检", "tag": "不通过"}]},
            {"episode_id": "b", "tags": []},
            {"episode_id": "c"},
        ]
        src = _src(items, tmp_path / "in.json")
        loader = DataLoader(src, output_path=tmp_path / "out",
                            task_name="t", info_section="acquisition_info")
        assert loader.skipped_count == 3
        assert loader.fetch_all() == []
        assert loader.total_count == 3

    def test_qc_not_applied_without_output_path(self, tmp_path: Path):
        # No output_path → no gating at all (raw pass-through), matching wm loader.
        src = _src([{"episode_id": "a"}], tmp_path / "in.json")
        loader = DataLoader(src)
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1


class TestEnrichment:
    def test_enriches_from_episode_subdir(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"segments": [{"start_idx": 0}]})
        src = _src([_item("a", tags=PASS_TAGS)], tmp_path / "in.json")
        loader = DataLoader(src, output_path=out)
        assert loader.fetch_all()[0]["segments"] == [{"start_idx": 0}]


class TestSkipGate:
    def test_skips_upstream_invalid(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"is_valid": False})
        src = _src([_item("a", tags=PASS_TAGS)], tmp_path / "in.json")
        loader = DataLoader(src, output_path=out, task_name="t", info_section="acquisition_info")
        assert loader.skipped_count == 1
        assert loader.fetch_all() == []

    def test_skips_already_processed(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_log(out, "a", {"acquisition_info": {"convert": {"is_valid": True}}})
        src = _src([_item("a", tags=PASS_TAGS)], tmp_path / "in.json")
        loader = DataLoader(src, output_path=out, task_name="convert",
                            info_section="acquisition_info", overwrite=False)
        assert loader.skipped_count == 1
        assert loader.fetch_all() == []

    def test_overwrite_reprocesses(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_log(out, "a", {"acquisition_info": {"convert": {"is_valid": True}}})
        src = _src([_item("a", tags=PASS_TAGS)], tmp_path / "in.json")
        loader = DataLoader(src, output_path=out, task_name="convert",
                            info_section="acquisition_info", overwrite=True)
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1

    def test_rule0_rerun_when_current_task_invalid(self, tmp_path: Path):
        out = tmp_path / "out"
        _write_delivery(out, "a", {"is_valid": False})
        _write_log(out, "a", {"acquisition_info": {"convert": {"is_valid": False}}})
        src = _src([_item("a", tags=PASS_TAGS)], tmp_path / "in.json")
        loader = DataLoader(src, output_path=out, task_name="convert",
                            info_section="acquisition_info")
        assert loader.skipped_count == 0
        assert len(loader.fetch_all()) == 1
