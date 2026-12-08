"""失败轮次只删除未完成样本，保留前面已发布成功的样本。"""

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HELPER = REPO_ROOT / "pipelines/scene2data/runtime/utils/sample_retention.sh"


class SampleRetentionTests(unittest.TestCase):
    def test_keeps_published_samples_and_removes_partial_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collect = root / "collect_data"
            (collect / "1").mkdir(parents=True)
            (collect / "1" / "saver_result.json").write_text(
                '{"status":"ok","frames":10}\n', encoding="utf-8")
            (collect / "2").mkdir()
            (collect / "2" / "saver_result.json").write_text(
                '{"status":"failed","frames":3}\n', encoding="utf-8")
            (collect / "3").mkdir()
            (collect / "3" / "depth.npy").write_bytes(b"partial")
            (collect / "scene_plans").mkdir()
            (collect / "scene_plans" / "all_tasks.txt").write_text(
                "Group 1\n", encoding="utf-8")

            result = subprocess.run(
                ["bash", "-c",
                 'source "$1"; remove_incomplete_samples "$2"',
                 "_", str(HELPER), str(collect)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertTrue((collect / "1").is_dir())
            self.assertTrue((collect / "1" / "saver_result.json").is_file())
            self.assertFalse((collect / "2").exists())
            self.assertFalse((collect / "3").exists())
            self.assertTrue((collect / "scene_plans").is_dir())

    def test_missing_collect_dir_is_not_an_error(self):
        result = subprocess.run(
            ["bash", "-c",
             'source "$1"; remove_incomplete_samples "$2"',
             "_", str(HELPER), "/tmp/zw-missing-collect-dir"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0,
                         result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
