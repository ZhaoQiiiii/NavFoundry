"""批次调度器的默认执行器必须指向复制后的 run_attempt.sh。"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
BATCH_DIR = REPO_ROOT / "pipelines/scene2data/tools/batch_collection"
RUN_ATTEMPT = REPO_ROOT / "pipelines/scene2data/runtime/utils/run_attempt.sh"
BATCH = REPO_ROOT / "pipelines/scene2data/runtime/utils/batch.sh"
CONFIG_SH = REPO_ROOT / "pipelines/scene2data/config.sh"
UTILS = REPO_ROOT / "pipelines/scene2data/runtime/utils"
sys.path.insert(0, str(BATCH_DIR))
from scene_plan import expected_samples  # noqa: E402
import scene_plan  # noqa: E402


def load_scheduler():
    sys.path.insert(0, str(BATCH_DIR))
    spec = importlib.util.spec_from_file_location(
        "scene2data_batch_scheduler_test", BATCH_DIR / "scheduler.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RealRunnerPathTests(unittest.TestCase):
    def test_plan_expected_samples_use_target_count(self):
        groups = [{"group_id": "1", "targets_in_group": 5}]
        self.assertEqual(expected_samples(groups, discrete=True), [5])
        self.assertEqual(expected_samples(groups, discrete=False), [1])

    def test_legacy_plan_with_executions_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks = Path(tmp)
            (tasks / "all_tasks.txt").write_text(
                "Group 1\n0 0 0 0 0 0\n"
                "1 0 0 0 0 0 0\n2 0 0 0 0 0 0\n"
                "3 0 0 0 0 0 0\n4 0 0 0 0 0 0\n5 0 0 0 0 0 0\n",
                encoding="utf-8")
            plan_file = tasks / "plan.json"
            plan_file.write_text(json.dumps({
                "schema": scene_plan.SCHEMA,
                "discrete": True,
                "executions_num": 3,
                "groups": [{
                    "group_id": "1",
                    "targets_in_group": 5,
                    "expected_samples": 15,
                }],
                "plan_sha256": scene_plan.plan_summary(tasks),
            }), encoding="utf-8")
            errors = scene_plan.validate(plan_file, tasks)
            self.assertIn("legacy executions_num is not supported", errors)
            self.assertIn(
                "expected sample counts do not match all_tasks.txt", errors)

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


    def test_batch_wrapper_passes_no_wam_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collection = root / "pipelines/scene2data"
            runtime = collection / "runtime"
            utils = runtime / "utils"
            configs = collection / "configs"
            tools = collection / "tools/batch_collection"
            for path in (utils, configs, tools):
                path.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BATCH, utils / "batch.sh")
            shutil.copyfile(CONFIG_SH, collection / "config.sh")
            for name in ("config_loader.py", "collection_config.py",
                         "read_config.py"):
                shutil.copyfile(UTILS / name, utils / name)
            shutil.copyfile(
                REPO_ROOT / "pipelines/scene2data/configs/base.yaml",
                configs / "base.yaml")
            venv_bin = collection / ".venv/bin"
            venv_bin.mkdir(parents=True)
            (venv_bin / "python3").symlink_to(sys.executable)
            argv_file = root / "argv.json"
            (tools / "scheduler.py").write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                f"Path({str(argv_file)!r}).write_text("
                "json.dumps(sys.argv[1:]), encoding='utf-8')\n"
                "sys.exit(0)\n",
                encoding="utf-8")
            env = os.environ.copy()
            env["COLLECTION_CONFIG"] = str(configs / "base.yaml")
            result = subprocess.run(
                ["bash", str(utils / "batch.sh"), "--batch-id", "test_batch"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            argv = json.loads(argv_file.read_text(encoding="utf-8"))
        self.assertEqual(argv[0], "run")
        self.assertFalse(
            [arg for arg in argv if arg.startswith("--wam")], argv)


if __name__ == "__main__":
    unittest.main()
