"""Tests for DataSaver: split delivery data (save_result) vs bookkeeping (save_info)."""

import json
from pathlib import Path

from video2data.shared import DataSaver


# ═══════════════════════════════════════════════════════════════════════════
# save_result — delivery data at output_dir/output/<stem>.json
# ═══════════════════════════════════════════════════════════════════════════

class TestSaveResult:
    def test_writes_item_fields_to_top_level_file(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        item = {"video_path": "/data/clip_001.mp4", "video_id": "clip_001", "id": 42}

        saver.save_result(item)

        out = tmp_path / "output" / "clip_001.json"
        assert out.exists()
        data = json.loads(out.read_text())
        assert data["video_path"] == "/data/clip_001.mp4"
        assert data["id"] == 42

    def test_result_data_merged_into_top_level(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        item = {"video_path": "/data/clip_001.mp4", "video_id": "clip_001"}

        saver.save_result(item, {"segments": [{"start_idx": 0, "end_idx": 10}]})

        data = json.loads((tmp_path / "output" / "clip_001.json").read_text())
        assert data["segments"] == [{"start_idx": 0, "end_idx": 10}]

    def test_is_valid_set_when_provided(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        saver.save_result({"video_path": "/d/v.mp4", "video_id": "v"}, is_valid=False)

        data = json.loads((tmp_path / "output" / "v.json").read_text())
        assert data["is_valid"] is False

    def test_is_valid_absent_when_not_provided(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        saver.save_result({"video_path": "/d/v.mp4", "video_id": "v"})

        data = json.loads((tmp_path / "output" / "v.json").read_text())
        assert "is_valid" not in data

    def test_accumulates_across_calls(self, tmp_path: Path):
        saver = DataSaver(tmp_path)
        item = {"video_path": "/d/v.mp4", "video_id": "v"}

        saver.save_result(item, {"segments": [1]}, is_valid=True)
        saver.save_result(item, {"caption_locomotion": {"task_text": ""}})

        data = json.loads((tmp_path / "output" / "v.json").read_text())
        assert data["segments"] == [1]
        assert data["caption_locomotion"] == {"task_text": ""}
        assert data["is_valid"] is True  # preserved from first call

    def test_does_not_write_info_section_to_delivery_file(self, tmp_path: Path):
        saver = DataSaver(tmp_path, info_section="acquisition_info")
        saver.save_result({"video_path": "/d/v.mp4", "video_id": "v"}, is_valid=True)

        data = json.loads((tmp_path / "output" / "v.json").read_text())
        assert "acquisition_info" not in data

    def test_video_id_keys_the_file(self, tmp_path: Path):
        # md5 identity: two videos sharing a basename land in distinct files.
        saver = DataSaver(tmp_path)
        saver.save_result({"video_path": "/dataset_a/v.mp4", "video_id": "md5aaa"})
        saver.save_result({"video_path": "/dataset_b/v.mp4", "video_id": "md5bbb"})

        assert (tmp_path / "output" / "md5aaa.json").exists()
        assert (tmp_path / "output" / "md5bbb.json").exists()
        assert not (tmp_path / "output" / "v.json").exists()


# ═══════════════════════════════════════════════════════════════════════════
# save_info — bookkeeping at output_dir/log/info/<stem>.json
# ═══════════════════════════════════════════════════════════════════════════

class TestSaveInfo:
    def test_writes_under_log_dir(self, tmp_path: Path):
        saver = DataSaver(tmp_path, info_section="acquisition_info")
        saver.save_info({"video_path": "/d/v.mp4", "video_id": "v"}, "format_convert", is_valid=True)

        assert (tmp_path / "log" / "info" / "v.json").exists()
        assert not (tmp_path / "output" / "v.json").exists()  # not in delivery location

    def test_nested_under_info_section_and_task_name(self, tmp_path: Path):
        saver = DataSaver(tmp_path, info_section="acquisition_info")
        saver.save_info(
            {"video_path": "/d/v.mp4", "video_id": "v"}, "format_convert",
            {"format_convert": True}, is_valid=True, invalid_reason="",
        )

        data = json.loads((tmp_path / "log" / "info" / "v.json").read_text())
        section = data["acquisition_info"]["format_convert"]
        assert section["is_valid"] is True
        assert section["invalid_reason"] == ""
        assert section["format_convert"] is True

    def test_invalid_reason_recorded(self, tmp_path: Path):
        saver = DataSaver(tmp_path, info_section="acquisition_info")
        saver.save_info(
            {"video_path": "/d/v.mp4", "video_id": "v"}, "format_convert",
            is_valid=False, invalid_reason="unreadable video",
        )

        data = json.loads((tmp_path / "log" / "info" / "v.json").read_text())
        assert data["acquisition_info"]["format_convert"]["invalid_reason"] == "unreadable video"

    def test_no_section_falls_back_to_top_level(self, tmp_path: Path):
        saver = DataSaver(tmp_path, info_section=None)
        saver.save_info({"video_path": "/d/v.mp4", "video_id": "v"}, "mytask", is_valid=True)

        data = json.loads((tmp_path / "log" / "info" / "v.json").read_text())
        assert data["mytask"]["is_valid"] is True
        assert "acquisition_info" not in data

    def test_two_tasks_accumulate_in_same_log_file(self, tmp_path: Path):
        saver_a = DataSaver(tmp_path, info_section="acquisition_info")
        saver_b = DataSaver(tmp_path, info_section="annotation_info")
        item = {"video_path": "/d/v.mp4", "video_id": "v"}

        saver_a.save_info(item, "format_convert", is_valid=True)
        saver_b.save_info(item, "caption", is_valid=True)

        data = json.loads((tmp_path / "log" / "info" / "v.json").read_text())
        assert data["acquisition_info"]["format_convert"]["is_valid"] is True
        assert data["annotation_info"]["caption"]["is_valid"] is True
