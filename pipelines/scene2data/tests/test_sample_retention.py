"""失败轮次只删除未完成样本，保留前面已发布成功的样本。"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HELPER = REPO_ROOT / "pipelines/scene2data/runtime/utils/sample_retention.sh"


def remove_samples(collect_dir):
    return subprocess.run(
        ["bash", "-c",
         'source "$1"; remove_incomplete_samples "$2"',
         "_", str(HELPER), str(collect_dir)],
        capture_output=True, text=True,
    )


class SampleRetentionTests(unittest.TestCase):
    def test_keeps_published_samples_and_removes_partial_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collect = root / "collect_data"
            (collect / "1").mkdir(parents=True)
            (collect / "1" / "record.json").write_text(
                '{"status":"ok","frames":10}\n', encoding="utf-8")
            (collect / "2").mkdir()
            (collect / "2" / "record.json").write_text(
                '{"status":"failed","frames":3}\n', encoding="utf-8")
            (collect / "3").mkdir()
            (collect / "3" / "depth.npy").write_bytes(b"partial")
            (collect / "scene_plans").mkdir()
            (collect / "scene_plans" / "all_tasks.txt").write_text(
                "Group 1\n", encoding="utf-8")

            result = remove_samples(collect)
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertTrue((collect / "1").is_dir())
            self.assertTrue((collect / "1" / "record.json").is_file())
            self.assertFalse((collect / "2").exists())
            self.assertFalse((collect / "3").exists())
            self.assertTrue((collect / "scene_plans").is_dir())

    def test_keeps_record_ok_and_deletes_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            collect = Path(tmp) / "collect_data"
            ok = collect / "1"
            failed = collect / "2"
            for path, status in ((ok, "ok"), (failed, "failed")):
                path.mkdir(parents=True)
                (path / "record.json").write_text(
                    json.dumps({"status": status}, indent=2))
            remove_samples(collect)
            self.assertTrue(ok.exists())
            self.assertFalse(failed.exists())

    def test_compact_and_newline_json_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            collect = Path(tmp) / "collect_data"
            for index, payload in enumerate((
                    '{"status": "ok"}',
                    '{\n  "status": "ok"\n}\n'), start=1):
                path = collect / str(index)
                path.mkdir(parents=True)
                (path / "record.json").write_text(payload,
                                                  encoding="utf-8")
            remove_samples(collect)
            for index in (1, 2):
                self.assertTrue((collect / str(index)).exists())

    def test_bad_json_and_non_object_are_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            collect = Path(tmp) / "collect_data"
            (collect / "1").mkdir(parents=True)
            (collect / "1" / "record.json").write_text("{oops")
            (collect / "2").mkdir()
            (collect / "2" / "record.json").write_text("[]")
            remove_samples(collect)
            self.assertFalse((collect / "1").exists())
            self.assertFalse((collect / "2").exists())

    def test_tmp_record_is_not_a_publication_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            collect = Path(tmp) / "collect_data"
            (collect / "1").mkdir(parents=True)
            (collect / "1" / "record.json.tmp").write_text(
                '{"status": "ok"}')
            remove_samples(collect)
            self.assertFalse((collect / "1").exists())

    def test_missing_collect_dir_is_not_an_error(self):
        result = remove_samples("/tmp/zw-missing-collect-dir")
        self.assertEqual(result.returncode, 0,
                         result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
