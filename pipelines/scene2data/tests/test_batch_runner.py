"""批次调度器的默认执行器必须指向复制后的 run_scene.sh。"""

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
RUN_SCENE = REPO_ROOT / "pipelines/scene2data/runtime/utils/run_scene.sh"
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

    def test_run_uses_copied_run_scene_script(self):
        scheduler = load_scheduler()
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp) / "scene-work"
            work_dir.mkdir()
            spec = {
                "batch_dir": Path(tmp) / "batch",
                "batch_id": "batch_1",
                "scene_key": "scene_1",
                "scene_dir": Path(tmp) / "scene",
                "work_dir": work_dir,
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

        self.assertEqual(cmd[1], str(RUN_SCENE))
        self.assertIn("--work-dir", cmd)
        self.assertNotIn("--attempt-id", cmd)
        self.assertTrue(RUN_SCENE.is_file())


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


    def test_batch_wrapper_reads_yaml_batch_section(self):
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
            base_text = (
                REPO_ROOT / "pipelines/scene2data/configs/base.yaml"
            ).read_text(encoding="utf-8")
            for old, new in (
                    ('  batch_id: ""', "  batch_id: yaml_batch"),
                    ("  concurrency: auto", "  concurrency: 2"),
                    ('  gpu: ""', "  gpu: all"),
                    ("  timeout: 3600", "  timeout: 1200")):
                self.assertIn(old, base_text)
                base_text = base_text.replace(old, new)
            (configs / "base.yaml").write_text(base_text, encoding="utf-8")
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
            env["BATCH_DIR"] = str(root / "batch")
            result = subprocess.run(
                ["bash", str(utils / "batch.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            argv = json.loads(argv_file.read_text(encoding="utf-8"))
        def value_after(flag):
            return argv[argv.index(flag) + 1]
        self.assertEqual(value_after("--batch-id"), "yaml_batch")
        self.assertEqual(value_after("--concurrency"), "2")
        self.assertEqual(value_after("--gpu"), "all")
        self.assertEqual(value_after("--timeout"), "1200")

    def test_batch_wrapper_defaults_batch_id_to_minute_format(self):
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
            env["BATCH_DIR"] = str(root / "batch")
            result = subprocess.run(
                ["bash", str(utils / "batch.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            argv = json.loads(argv_file.read_text(encoding="utf-8"))
        batch_id = argv[argv.index("--batch-id") + 1]
        self.assertRegex(batch_id, r"^batch_\d{8}_\d{4}$")


    def test_run_scene_container_name_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = root / "batch"
            batch.mkdir()
            plan = root / "plan"
            plan.mkdir()
            (plan / "all_tasks.txt").write_text(
                "Group 1\n0 0 0 0 0 0 7\n1 0 0 0 0 0 7\n",
                encoding="utf-8")
            (plan / "prompts.txt").write_text("Group 1\n找椅子\n", encoding="utf-8")
            (plan / "offset.txt").write_text("0.1 0.2 0.0\n", encoding="utf-8")
            (plan / "plan.json").write_text(
                '{"schema": "zero-foundry/scene-plan-v1"}\n', encoding="utf-8")
            stub_bin = root / "bin"
            stub_bin.mkdir()
            docker_log = root / "docker.log"
            marker = root / "container_exists"
            fake_docker = stub_bin / "docker"
            fake_docker.write_text(
                "#!/bin/bash\n"
                'echo "$*" >> "$FAKE_DOCKER_LOG"\n'
                'if [ "$1" = "image" ]; then exit 0; fi\n'
                'if [ "$1" = "network" ]; then exit 0; fi\n'
                'if [ "$1" = "run" ]; then\n'
                '  case "$*" in *--name\\ zero-foundry-robokit-service*) exit 0 ;; esac\n'
                '  touch "$FAKE_DOCKER_MARKER"; exit 0\n'
                'fi\n'
                'if [ "$1" = "ps" ]; then\n'
                '  if [ -f "$FAKE_DOCKER_MARKER" ]; then echo fake-container; fi\n'
                '  exit 0\n'
                'fi\n'
                'if [ "$1" = "inspect" ]; then\n'
                '  case "$*" in\n'
                '    *State.Running*) echo false ;;\n'
                '    *State.ExitCode*) echo 0 ;;\n'
                '    *) echo "" ;;\n'
                '  esac\n'
                '  exit 0\n'
                'fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{stub_bin}:{env['PATH']}"
            env["FAKE_DOCKER_LOG"] = str(docker_log)
            env["FAKE_DOCKER_MARKER"] = str(marker)
            env["RENDERER_LOG_DIR"] = str(root / "renderer-logs")

            scene = root / "datasets/InteriorGS/0001_839920"
            scene.mkdir(parents=True)
            work_dir = root / "scenes/work"
            result = subprocess.run(
                [
                    "bash", str(RUN_SCENE),
                    "--batch-dir", str(batch),
                    "--batch-id", "batch_20261217_1446",
                    "--scene-key", "InteriorGS.0001_839920.point.deadbeef0000",
                    "--scene-dir", str(scene),
                    "--work-dir", str(work_dir),
                    "--collect-only",
                    "--plan-dir", str(plan),
                    "--target-type", "point",
                    "--yaw-mode", "LOOK_TARGET",
                    "--groups", "1",
                    "--targets", "1",
                    "--lidar-enabled", "False",
                    "--gpu", "all",
                    "--image", "zero-foundry:scene2data",
                    "--timeout", "5",
                    "--nav-eval",
                ],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            log_text = docker_log.read_text(encoding="utf-8")
            self.assertIn(
                "run -d --name zf-batch_20261217_1446-dataset_InteriorGS-scene_0001_839920",
                log_text,
            )
            self.assertIn("zero-foundry.batch_id=batch_20261217_1446", log_text)
            self.assertIn(
                "zero-foundry.scene_key=InteriorGS.0001_839920.point.deadbeef0000",
                log_text,
            )
            self.assertIn("zero-foundry.role=collection-scene", log_text)
            self.assertNotIn("zero-foundry.attempt_id", log_text)
            self.assertIn(f"{work_dir}:/workspace/scene:rw", log_text)
            scene_env = (work_dir / "scene.env").read_text(encoding="utf-8")
            self.assertIn("SCENE_WORK_DIR=/workspace/scene", scene_env)
            self.assertIn("NAV_EVAL_DIR=/workspace/scene/navigation_eval", scene_env)
            self.assertTrue((work_dir / "scene_status.json").is_file())
            self.assertFalse((work_dir / "attempt_status.json").exists())

            marker.unlink()
            docker_log.write_text("", encoding="utf-8")
            weird_scene = root / "datasets/My Data/0001 839"
            weird_scene.mkdir(parents=True)
            result = subprocess.run(
                [
                    "bash", str(RUN_SCENE),
                    "--batch-dir", str(batch),
                    "--batch-id", "batch_20261217_1446",
                    "--scene-key", "My-Data.0001-839.point.deadbeef0000",
                    "--scene-dir", str(weird_scene),
                    "--work-dir", str(root / "scenes/weird"),
                    "--collect-only",
                    "--plan-dir", str(plan),
                    "--target-type", "point",
                    "--yaw-mode", "LOOK_TARGET",
                    "--groups", "1",
                    "--targets", "1",
                    "--lidar-enabled", "False",
                    "--gpu", "all",
                    "--image", "zero-foundry:scene2data",
                    "--timeout", "5",
                ],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                "run -d --name zf-batch_20261217_1446-dataset_My-Data-scene_0001-839",
                docker_log.read_text(encoding="utf-8"),
            )


    def test_create_scene_cleans_matching_stale_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            plans_dir = root / "plans"
            datasets = root / "datasets"
            for path in (work_dir, plans_dir, datasets):
                path.mkdir()
            stub_bin = root / "bin"
            stub_bin.mkdir()
            docker_log = root / "docker.log"
            marker = root / "container_exists"
            fake_docker = stub_bin / "docker"
            fake_docker.write_text(
                "#!/bin/bash\n"
                'echo "$*" >> "$FAKE_DOCKER_LOG"\n'
                'if [ "$1" = "image" ] || [ "$1" = "network" ]; then exit 0; fi\n'
                'if [ "$1" = "ps" ]; then echo stale-container; exit 0; fi\n'
                'if [ "$1" = "inspect" ]; then\n'
                '  case "$*" in\n'
                '    *zero-foundry.batch_id*) echo "$FAKE_BATCH_LABEL" ;;\n'
                '    *zero-foundry.scene_key*) echo "$FAKE_SCENE_LABEL" ;;\n'
                '    *) echo "" ;;\n'
                '  esac\n'
                '  exit 0\n'
                'fi\n'
                'if [ "$1" = "run" ]; then touch "$FAKE_DOCKER_MARKER"; exit 0; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            container = (
                REPO_ROOT / "pipelines/scene2data/runtime/utils/container.sh"
            )
            base_env = os.environ.copy()
            base_env["PATH"] = f"{stub_bin}:{base_env['PATH']}"
            base_env["FAKE_DOCKER_LOG"] = str(docker_log)
            base_env["FAKE_DOCKER_MARKER"] = str(marker)
            base_env["FAKE_BATCH_LABEL"] = "batch_demo"
            base_env["FAKE_SCENE_LABEL"] = "scene_key"

            cmd = [
                "bash", str(container), "create-scene",
                "--container", "stale-container",
                "--image", "zero-foundry:scene2data",
                "--work-dir", str(work_dir),
                "--plans-dir", str(plans_dir),
                "--batch-id", "batch_demo",
                "--scene-key", "scene_key",
                "--datasets-dir", str(datasets),
                "--gpu", "all",
            ]
            result = subprocess.run(
                cmd, env=base_env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            log_text = docker_log.read_text(encoding="utf-8")
            self.assertIn("rm -f stale-container", log_text)
            self.assertIn("run -d", log_text)
            self.assertIn("--name stale-container", log_text)
            self.assertIn("zero-foundry.role=collection-scene", log_text)

            marker.unlink()
            docker_log.write_text("", encoding="utf-8")
            mismatch_env = base_env.copy()
            mismatch_env["FAKE_BATCH_LABEL"] = "other_batch"
            result = subprocess.run(
                cmd, env=mismatch_env, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)
            mismatch_log = docker_log.read_text(encoding="utf-8")
            self.assertNotIn("rm -f stale-container", mismatch_log)
            self.assertNotIn("run -d", mismatch_log)


    def test_run_scene_does_not_remove_foreign_container_when_create_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = root / "batch"
            batch.mkdir()
            plan = root / "plan"
            plan.mkdir()
            (plan / "plan.json").write_text("{}\n", encoding="utf-8")
            stub_bin = root / "bin"
            stub_bin.mkdir()
            docker_log = root / "docker.log"
            marker = root / "container_exists"
            marker.touch()
            fake_docker = stub_bin / "docker"
            fake_docker.write_text(
                "#!/bin/bash\n"
                'echo "$*" >> "$FAKE_DOCKER_LOG"\n'
                'if [ "$1" = "image" ] || [ "$1" = "network" ]; then exit 0; fi\n'
                'if [ "$1" = "ps" ]; then echo foreign-container; exit 0; fi\n'
                'if [ "$1" = "inspect" ]; then\n'
                '  case "$*" in\n'
                '    *zero-foundry.batch_id*) echo "other_batch" ;;\n'
                '    *zero-foundry.scene_key*) echo "other_scene" ;;\n'
                '    *State.Running*) echo false ;;\n'
                '    *State.ExitCode*) echo 1 ;;\n'
                '    *) echo "" ;;\n'
                '  esac\n'
                '  exit 0\n'
                'fi\n'
                'if [ "$1" = "run" ]; then\n'
                '  case "$*" in *--name\\ zero-foundry-robokit-service*) exit 0 ;; esac\n'
                '  exit 0\n'
                'fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{stub_bin}:{env['PATH']}"
            env["FAKE_DOCKER_LOG"] = str(docker_log)
            env["FAKE_DOCKER_MARKER"] = str(marker)
            env["RENDERER_LOG_DIR"] = str(root / "renderer-logs")
            scene = root / "datasets/InteriorGS/0001_839920"
            scene.mkdir(parents=True)
            result = subprocess.run(
                [
                    "bash", str(RUN_SCENE),
                    "--batch-dir", str(batch),
                    "--batch-id", "batch_20261217_1446",
                    "--scene-key", "InteriorGS.0001_839920.point.deadbeef0000",
                    "--scene-dir", str(scene),
                    "--work-dir", str(root / "scenes/work"),
                    "--collect-only",
                    "--plan-dir", str(plan),
                    "--target-type", "point",
                    "--yaw-mode", "LOOK_TARGET",
                    "--groups", "1",
                    "--targets", "1",
                    "--lidar-enabled", "False",
                    "--gpu", "all",
                    "--image", "zero-foundry:scene2data",
                    "--timeout", "5",
                ],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)
            log_text = docker_log.read_text(encoding="utf-8")
            self.assertNotIn(
                "rm -f zf-batch_20261217_1446-dataset_InteriorGS-scene_0001_839920",
                log_text,
            )
            self.assertNotIn(
                "run -d --name zf-batch_20261217_1446-dataset_InteriorGS-scene_0001_839920",
                log_text,
            )


if __name__ == "__main__":
    unittest.main()
