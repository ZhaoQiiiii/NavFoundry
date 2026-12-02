"""Tests for wam DataSaver: delivery to <task_name>/<session_id>/episode_<n>/episode.json."""

import json
from pathlib import Path

from wam_pipeline.common.data_io.data_saver import DataSaver, _dumps_compact


class TestCompactDump:
    def test_scalar_lists_inline_dict_lists_expanded(self):
        data = {"shape": [10, 14], "names": ["a", "b"],
                "segments": [{"id": 0}, {"id": 1}]}
        s = _dumps_compact(data)
        assert json.loads(s) == data                    # valid + round-trips
        assert '"shape": [10, 14]' in s                 # scalar list inline
        assert '"names": ["a", "b"]' in s
        assert s.count('"id"') == 2                      # dict list expanded
        assert '{\n' in s or '{ ' not in s              # dicts still indented

    def test_empty_containers(self):
        assert _dumps_compact({"a": [], "b": {}}) == '{\n  "a": [],\n  "b": {}\n}'


# Delivery dir mirrors the source tree: last 3 segments of episode_link.
_LINK = "tos://manifold-obs/collect_data/agilex/flip/260714/episode_1/"
_REL = Path("flip") / "260714" / "episode_1"


def _item(**extra) -> dict:
    return {"episode_id": "ep1", "episode_link": _LINK, **extra}


class TestSaveResult:
    def test_writes_to_source_mirroring_dir(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        saver.save_result(_item())

        out = tmp_path / _REL / "episode.json"
        assert out.exists()
        data = json.loads(out.read_text())
        assert data["episode_id"] == "ep1"

    def test_only_episode_id_kept_by_default(self, tmp_path: Path):
        # Default keep_fields = {"episode_id"}: all other ingest metadata dropped.
        saver = DataSaver(tmp_path)
        saver.save_result(_item(id=42, tags=[{"a": 1}], device_name="ti5",
                                collector_id="x", create_time="t"))
        data = json.loads((tmp_path / _REL / "episode.json").read_text())
        assert data["episode_id"] == "ep1"
        for k in ("id", "tags", "device_name", "collector_id", "create_time",
                  "episode_link"):
            assert k not in data

    def test_keep_fields_allowlist_honored(self, tmp_path: Path):
        saver = DataSaver(tmp_path, keep_fields={"episode_id", "task_name"})
        saver.save_result(_item(id=42, task_name="sorting_clothes"))
        data = json.loads((tmp_path / _REL / "episode.json").read_text())
        assert data["episode_id"] == "ep1"
        assert data["task_name"] == "sorting_clothes"
        assert "id" not in data

    def test_result_data_merged(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        saver.save_result(_item(), {"segments": [{"start_idx": 0}]})
        data = json.loads((tmp_path / _REL / "episode.json").read_text())
        assert data["segments"] == [{"start_idx": 0}]

    def test_is_valid_set_when_provided(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        saver.save_result(_item(), is_valid=False)
        data = json.loads((tmp_path / _REL / "episode.json").read_text())
        assert data["is_valid"] is False

    def test_is_valid_absent_when_not_provided(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        saver.save_result(_item())
        data = json.loads((tmp_path / _REL / "episode.json").read_text())
        assert "is_valid" not in data

    def test_accumulates_across_calls(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        item = _item()
        saver.save_result(item, {"segments": [1]}, is_valid=True)
        saver.save_result(item, {"task_text": "x"})
        data = json.loads((tmp_path / _REL / "episode.json").read_text())
        assert data["segments"] == [1]
        assert data["task_text"] == "x"
        assert data["is_valid"] is True

    def test_does_not_write_info_section_to_delivery(self, tmp_path: Path):
        saver = DataSaver(tmp_path, info_section="acquisition_info")
        saver.save_result(_item(), is_valid=True)
        data = json.loads((tmp_path / _REL / "episode.json").read_text())
        assert "acquisition_info" not in data


class TestSaveInfo:
    def test_writes_flat_under_log_info(self, tmp_path: Path):
        saver = DataSaver(tmp_path, info_section="acquisition_info")
        saver.save_info({"episode_id": "ep1"}, "format_convert", is_valid=True)
        assert (tmp_path / "log" / "info" / "ep1.json").exists()
        assert not (tmp_path / _REL / "episode.json").exists()

    def test_nested_under_section_and_task(self, tmp_path: Path):
        saver = DataSaver(tmp_path, info_section="acquisition_info")
        saver.save_info({"episode_id": "ep1"}, "format_convert",
                        {"format_convert": True}, is_valid=True, invalid_reason="")
        data = json.loads((tmp_path / "log" / "info" / "ep1.json").read_text())
        section = data["acquisition_info"]["format_convert"]
        assert section["is_valid"] is True
        assert section["format_convert"] is True

    def test_two_tasks_accumulate(self, tmp_path: Path):
        item = {"episode_id": "ep1"}
        DataSaver(tmp_path, info_section="acquisition_info").save_info(item, "convert", is_valid=True)
        DataSaver(tmp_path, info_section="annotation_info").save_info(item, "caption", is_valid=True)
        data = json.loads((tmp_path / "log" / "info" / "ep1.json").read_text())
        assert data["acquisition_info"]["convert"]["is_valid"] is True
        assert data["annotation_info"]["caption"]["is_valid"] is True
