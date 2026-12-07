"""批次调度器的默认执行器必须指向复制后的 run_attempt.sh。"""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
BATCH_DIR = REPO_ROOT / "pipelines/scene2data/tools/batch_collection"
RUN_ATTEMPT = REPO_ROOT / "pipelines/scene2data/scripts/host/run_attempt.sh"


def load_scheduler():
    sys.path.insert(0, str(BATCH_DIR))
    spec = importlib.util.spec_from_file_location(
        "scene2data_batch_scheduler_test", BATCH_DIR / "scheduler.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RealRunnerPathTests(unittest.TestCase):
    def test_run_uses_copied_run_attempt_script(self):
        scheduler = load_scheduler()
        with tempfile.TemporaryDirectory() as tmp:
            attempt_dir = Path(tmp) / "attempt"
            attempt_dir.mkdir()
            spec = {
                "batch_dir": Path(tmp) / "batch",
                "batch_id": "batch_1",
                "attempt_id": "attempt_1",
                "scene_key": "scene_1",
                "scene_dir": Path(tmp) / "scene",
                "attempt_dir": attempt_dir,
                "target_type": "point",
                "yaw_mode": "LOOK_TARGET",
                "groups": 1,
                "executions": 1,
                "targets": 1,
                "lidar": False,
                "gpu": "all",
                "image": "zero-foundry:scene2data",
                "timeout": 60,
                "collect_only": True,
                "group_ids": [],
            }
            with mock.patch.object(
                scheduler.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "", ""),
            ) as run:
                scheduler.RealRunner(REPO_ROOT).run(spec)
            cmd = run.call_args.args[0]

        self.assertEqual(cmd[1], str(RUN_ATTEMPT))
        self.assertTrue(RUN_ATTEMPT.is_file())


if __name__ == "__main__":
    unittest.main()
