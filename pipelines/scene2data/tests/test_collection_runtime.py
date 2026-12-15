import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
COLLECTION = REPO_ROOT / "pipelines/scene2data"
SCRIPTS = COLLECTION / "scripts"
RUNTIME = COLLECTION / "runtime"
UTILS = RUNTIME / "utils"
COLLECT_DATASET = RUNTIME / "dataset.sh"
COLLECT_GROUP = RUNTIME / "group.sh"
ATTEMPT_ENTRY = UTILS / "attempt_entry.sh"
DATASET_ENTRY = UTILS / "dataset_entry.sh"
MANAGER = UTILS / "manager.sh"
SCENE = UTILS / "scene_entry.sh"
RUN_ATTEMPT = UTILS / "run_attempt.sh"
RUN_SUPER = UTILS / "run_super.sh"
BATCH = UTILS / "batch.sh"
COLLECT_SCENE = RUNTIME / "scene.sh"


class CollectionRuntimeTests(unittest.TestCase):
    def test_collect_dataset_sources_config_before_dataset_check(self):
        text = COLLECT_DATASET.read_text(encoding="utf-8")
        self.assertLess(
            text.index('source "$SCRIPT_DIR/../config.sh"'),
            text.index("数据集目录不存在"),
        )

    def test_collect_dataset_applies_runtime_max_scenes(self):
        text = COLLECT_DATASET.read_text(encoding="utf-8")
        self.assertIn("MAX_SCENES_NUM", text)
        self.assertNotIn("ZW_", text)

    def test_collect_group_applies_runtime_overrides(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn(
            "export LIDAR_RENDER_ENABLED VISUALIZATION_MODE",
            text,
        )
        self.assertIn("RECORD_COLOR RECORD_DEPTH CAPTURE_FPS", text)

    def test_collect_group_forwards_runtime_overrides_to_tmux(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("LIDAR_RENDER_ENABLED VISUALIZATION_MODE", text)
        self.assertIn("COLLECTION_CONFIG", text)

    def test_collect_group_forwards_goal_watchdog_env(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("GOAL_NO_MOTION_TIMEOUT", text)
        self.assertIn("GOAL_MOVEMENT_EPS", text)

    def test_collect_group_forwards_depth_size(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("DEPTH_WIDTH DEPTH_HEIGHT", text)

    def test_scene_entry_forwards_fallback_env(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn("SCENE_RETRY_BUDGET", text)
        self.assertIn("GOAL_NO_MOTION_TIMEOUT", text)
        self.assertIn("GOAL_MOVEMENT_EPS", text)

    def test_scene_resume_checks_whole_scene_before_finished(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn("scene-complete", text)

    def test_scene_entry_skips_finished_scene_before_container(self):
        text = SCENE.read_text(encoding="utf-8")
        status_index = text.index('scene_state.py" status')
        container_index = text.index('container.sh" "${CONTAINER_ARGS[@]}"')
        self.assertLess(status_index, container_index)
        self.assertIn('"$SCENE_STATUS" = "finished"', text)
        self.assertIn('"$SCENE_STATUS" = "failed"', text)
        self.assertIn("exit 10", text)

    def test_scene_entry_uses_clean_tmp(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn("COLLECT_CLEAN_TMP", text)
        self.assertIn("[clean_tmp]", text)
        self.assertIn("保留 $scene_ply", text)
        required = re.search(r"REQUIRED_FILES=\((.*?)\)", text, re.S)
        self.assertIsNotNone(required)
        self.assertIn("3dgs.ply", required.group(1))
        self.assertNotIn("COLLECT_CLEANUP_OUTPUT", text)

    def test_dataset_entry_does_not_clean_before_scene(self):
        text = DATASET_ENTRY.read_text(encoding="utf-8")
        self.assertNotIn("COLLECT_CLEAN_BEFORE", text)
        self.assertNotIn("COLLECT_CLEANUP_OUTPUT", text)
        self.assertNotIn('rm -rf "$DATASET_DIR/$scene/output"', text)

    def _prepare_dataset_entry_repo(self, root):
        collection = root / "pipelines/scene2data"
        runtime = collection / "runtime"
        utils = runtime / "utils"
        configs = collection / "configs"
        for path in (utils, runtime, configs):
            path.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DATASET_ENTRY, utils / "dataset_entry.sh")
        shutil.copyfile(
            REPO_ROOT / "pipelines/scene2data/config.sh",
            collection / "config.sh")
        for name in ("config_loader.py", "collection_config.py",
                     "read_config.py", "record_status.sh"):
            shutil.copyfile(UTILS / name, utils / name)
        state_tools = collection / "tools" / "data_collection"
        state_tools.mkdir(parents=True, exist_ok=True)
        for name in ("scene_state.py", "sample_layout.py", "sample_summary.py"):
            shutil.copyfile(
                REPO_ROOT / "pipelines/scene2data/tools/data_collection"
                / name,
                state_tools / name)
        return collection, utils, configs

    def _write_dataset_entry_config(self, configs, datasets, output,
                                    start_at=""):
        config = configs / "base.yaml"
        config.write_text(textwrap.dedent(f"""
            profile: zero-foundry-collection
            container: {{name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data, renderer_image: robokit:latest}}
            paths: {{datasets_dir: "{datasets}", data_output_dir: "{output}"}}
            dataset: {{name: InteriorGS, target_scene: "", target_type: point}}
            preprocess:
              denoise: {{max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}}
            collection: {{max_scenes: 10, lidar_render_enabled: true, start_at: "{start_at}"}}
            task: {{groups: 1, targets: 1}}
        """), encoding="utf-8")
        return config

    def _write_scene_state(self, collection, output_dataset, scene, status):
        scene_output = output_dataset / scene
        scene_output.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable,
             str(collection / "tools/data_collection/scene_state.py"),
             "update", "--scene-dir", str(scene_output),
             "--target-type", "point", "--status", status,
             "--exit-code", "0"],
            check=True, capture_output=True, text=True)

    def test_dataset_entry_enumerates_unprocessed_scenes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, utils, configs = self._prepare_dataset_entry_repo(root)

            datasets = root / "datasets"
            compressed = datasets / "InteriorGS" / "scene_compressed"
            ready = datasets / "InteriorGS" / "scene_ready"
            not_a_scene = datasets / "InteriorGS" / "not_a_scene"
            compressed.mkdir(parents=True)
            (compressed / "3dgs_compressed.ply").write_bytes(b"ply\n")
            (ready / "output").mkdir(parents=True)
            (ready / "3dgs_compressed.ply").write_bytes(b"ply\n")
            (ready / "output" / "3dgs.ply").write_bytes(b"ply\n")
            not_a_scene.mkdir()
            (not_a_scene / "labels.json").write_text("{}", encoding="utf-8")

            config = self._write_dataset_entry_config(
                configs, datasets, root / "output")
            env = os.environ.copy()
            env.update({
                "COLLECTION_CONFIG": str(config),
                "MAX_SCENES_NUM": "10",
            })
            result = subprocess.run(
                ["bash", str(utils / "dataset_entry.sh"), "--dry-run"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertIn("[dry-run] scene_compressed", result.stdout)
            self.assertIn("[dry-run] scene_ready", result.stdout)
            self.assertNotIn("not_a_scene", result.stdout)

    def test_dataset_entry_auto_starts_at_first_unattempted_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collection, utils, configs = self._prepare_dataset_entry_repo(root)

            datasets = root / "datasets"
            for scene in ("alpha", "bravo", "charlie", "delta"):
                scene_dir = datasets / "InteriorGS" / scene
                scene_dir.mkdir(parents=True)
                (scene_dir / "3dgs_compressed.ply").write_bytes(b"ply\n")
            output_dataset = root / "output" / "InteriorGS"
            self._write_scene_state(
                collection, output_dataset, "alpha", "finished")
            self._write_scene_state(
                collection, output_dataset, "bravo", "partial")

            config = self._write_dataset_entry_config(
                configs, datasets, root / "output", start_at="auto")
            env = os.environ.copy()
            env.update({
                "COLLECTION_CONFIG": str(config),
                "MAX_SCENES_NUM": "10",
            })
            result = subprocess.run(
                ["bash", str(utils / "dataset_entry.sh"), "--dry-run"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertIn("[auto] 从 charlie 开始", result.stdout)
            self.assertIn("[dry-run] charlie", result.stdout)
            self.assertIn("[dry-run] delta", result.stdout)
            self.assertNotIn("[dry-run] alpha", result.stdout)
            self.assertNotIn("[dry-run] bravo", result.stdout)

    def test_dataset_entry_auto_exits_when_all_scenes_attempted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collection, utils, configs = self._prepare_dataset_entry_repo(root)

            datasets = root / "datasets"
            scene_dir = datasets / "InteriorGS" / "alpha"
            scene_dir.mkdir(parents=True)
            (scene_dir / "3dgs_compressed.ply").write_bytes(b"ply\n")
            self._write_scene_state(
                collection, root / "output" / "InteriorGS",
                "alpha", "finished")

            config = self._write_dataset_entry_config(
                configs, datasets, root / "output", start_at="auto")
            env = os.environ.copy()
            env.update({
                "COLLECTION_CONFIG": str(config),
                "MAX_SCENES_NUM": "10",
            })
            result = subprocess.run(
                ["bash", str(utils / "dataset_entry.sh"), "--dry-run"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertIn("没有未尝试过的场景", result.stdout)

    def test_collect_help_uses_clean_tmp(self):
        text = (SCRIPTS / "collect.sh").read_text(encoding="utf-8")
        self.assertIn("collection.clean_tmp", text)
        self.assertNotIn("cleanup_output", text)
        self.assertNotIn("clean_before", text)

    def test_run_super_passes_configured_max_vel(self):
        text = RUN_SUPER.read_text(encoding="utf-8")
        self.assertIn('--max-vel "$MAX_VEL"', text)
        self.assertIn('MAX_VEL="${MAX_VEL:-3.0}"', text)

    def test_collect_group_uses_service_session(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn(
            'RENDERER_DIR="${RENDERER_DIR:-$(dirname "$TEMP_DIR")/renderer}"',
            text,
        )
        self.assertIn("renderer_service/client.py", text)
        self.assertIn("RENDERER_SESSION_ID", text)
        self.assertIn("renderer_service_failure_state", text)
        self.assertIn("exit 5", text)
        self.assertNotIn("renderer_sidecar.sh", text)

    def test_renderer_status_dirs_live_outside_temp(self):
        scene_text = SCENE.read_text(encoding="utf-8")
        self.assertIn('RENDERER_DIR="$COLLECTION_ROOT/renderer"', scene_text)
        self.assertIn('"$RENDERER_DIR/status"', scene_text)

        attempt_text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn('RENDERER_DIR="$ATTEMPT_DIR/work/renderer"', attempt_text)
        self.assertIn('"$RENDERER_DIR/status"', attempt_text)

    def test_scene_paths_do_not_include_target_type(self):
        for path in (COLLECT_SCENE, COLLECT_DATASET):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn('$SCENE_NAME/$TARGET_TYPE', text)
        manager_text = MANAGER.read_text(encoding="utf-8")
        self.assertIn('DATA="$DATA_OUTPUT_DIR/$DATASET_NAME"', manager_text)
        self.assertIn("for scene_dir in $DATA/*;", manager_text)
        self.assertIn("bash $DM record --scene_dir", manager_text)
        self.assertNotIn("bash $DM index", manager_text)
        self.assertNotIn("$READY", manager_text)
        self.assertNotIn("$STAGING", manager_text)

    def test_data_and_state_live_under_output_root(self):
        dataset_text = COLLECT_DATASET.read_text(encoding="utf-8")
        entry_text = DATASET_ENTRY.read_text(encoding="utf-8")
        for text in (dataset_text, entry_text):
            self.assertIn('scene_state.py" status', text)
            self.assertNotIn("progress", text)
            self.assertNotIn("target_failures", text)
            self.assertNotIn("DATA_OUTPUT_DIR/staging", text)
            self.assertNotIn("DATA_OUTPUT_DIR/ready", text)
        self.assertIn('DATA_ROOT="$DATA_OUTPUT_DIR"', dataset_text)
        self.assertIn('"$SRC_DIR" "$SCENE_DIR" "$DATA_ROOT"', dataset_text)
        self.assertIn(
            'SAVE_SCENE_DIR="$DATASET_DATA_DIR/$SCENE_NAME"', dataset_text)

        scene_text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn('DATA_ROOT="$3"', scene_text)
        self.assertIn(
            'SAVE_SCENE_DIR="$DATA_ROOT/$DATASET_NAME/$SCENE_NAME"',
            scene_text)
        self.assertIn(
            'TARGET_STATE_FILE="$SAVE_SCENE_DIR/states.json"', scene_text)
        self.assertNotIn("DATA_OUTPUT_DIR/target_failures", scene_text)
        self.assertNotIn("STAGING_DATA_DIR", scene_text)

        scene_entry_text = SCENE.read_text(encoding="utf-8")
        self.assertNotIn("DATA_OUTPUT_DIR/staging", scene_entry_text)
        self.assertNotIn("DATA_OUTPUT_DIR/ready", scene_entry_text)

    def test_execution_plumbing_removed(self):
        for path in (BATCH, RUN_ATTEMPT, COLLECT_DATASET, COLLECT_SCENE, SCENE, MANAGER):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("EXECUTIONS_NUM", text)
            self.assertNotIn("--executions", text)
        plan_text = (
            REPO_ROOT / "pipelines/scene2data/tools/batch_collection/scene_plan.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("--executions", plan_text)
        self.assertIn("legacy executions_num is not supported", plan_text)

    def test_successful_group_reports_one_pass(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn(
            'write_group_result "$GROUP_ID" complete "$EXPECTED_SAMPLES" '
            '"$ACTUAL_SAMPLES" "$cycle"', text)

    def test_collect_group_no_longer_launches_inprocess_renderers(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertNotIn("run_gsplat_render.sh", text)
        self.assertNotIn("run_lidar_render.sh", text)

    def test_scene_ensures_renderer_service(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn('renderer_service.sh" ensure', text)
        self.assertNotIn("renderer_sidecar.sh", text)
        self.assertNotIn("RENDERER_SUPERVISOR_PID", text)
        self.assertIn("rviz_sidecar.sh", text)

    def test_run_attempt_ensures_renderer_service(self):
        text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn('renderer_service.sh" ensure', text)
        self.assertNotIn("renderer_sidecar.sh", text)
        self.assertNotIn("RENDERER_SUPERVISOR_PID", text)

    def test_scene_forwards_lidar_runtime_override(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn(
            "export LIDAR_RENDER_ENABLED='$LIDAR_RENDER_ENABLED'", text)

    def test_no_config_env_fallbacks_remain(self):
        cases = (
            (REPO_ROOT / "pipelines/scene2data/scripts/build.sh",
             'CONTAINER_NAME="${CONTAINER_NAME:-zero-foundry}"'),
            (UTILS / "batch.sh",
             'TARGET_SCENE="${TARGET_SCENE_NAME:-}"'),
            (UTILS / "batch.sh",
             '${LIDAR_RENDER_ENABLED:-True}'),
            (UTILS / "scene_entry.sh",
             '${LIDAR_RENDER_ENABLED:-True}'),
            (UTILS / "run_super.sh",
             '${LIDAR_RENDER_ENABLED:-False}'),
            (COLLECT_GROUP,
             '${LIDAR_RENDER_ENABLED:-False}'),
        )
        for path, token in cases:
            self.assertNotIn(token, path.read_text(encoding="utf-8"), str(path))

    def test_attempt_entry_exports_runtime_overrides(self):
        text = ATTEMPT_ENTRY.read_text(encoding="utf-8")
        self.assertIn("LIDAR_RENDER_ENABLED", text)
        self.assertIn("VISUALIZATION_MODE", text)
        self.assertIn(
            'export RECORD_COLOR="${RECORD_COLOR:-True}"', text)
        self.assertIn(
            'export RECORD_DEPTH="${RECORD_DEPTH:-True}"', text)

    def test_scene_forwards_capture_flags(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn("export RECORD_COLOR='$RECORD_COLOR'", text)
        self.assertIn("export RECORD_DEPTH='$RECORD_DEPTH'", text)

    def test_collect_group_uses_capture_flags(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("RECORD_COLOR RECORD_DEPTH CAPTURE_FPS", text)

    def test_run_attempt_writes_capture_flags(self):
        text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn("RECORD_COLOR=", text)
        self.assertIn("RECORD_DEPTH=", text)

    def test_capture_fps_plumbing(self):
        attempt_text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn("CAPTURE_FPS", attempt_text)
        group_text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("RECORD_COLOR RECORD_DEPTH CAPTURE_FPS", group_text)

    def test_group_reports_partial_and_keeps_successful_samples(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("SAVE_FAILED_FILE", text)
        self.assertIn("GOAL_FAILED_FILE", text)
        self.assertIn("remove_incomplete_samples", text)
        self.assertIn("exit 7", text)
        self.assertNotIn("删除程序启动后创建的文件夹", text)

    def test_scene_archives_partial_groups(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn("PARTIAL_GROUPS", text)
        self.assertIn('"$GROUP_ID" partial', text)
        self.assertIn("GROUP_PARTIAL", text)

    def test_goal_sender_propagates_watchdog_exit_code(self):
        text = (UTILS / "run_goal_sender.sh").read_text(encoding="utf-8")
        self.assertIn('EXIT_CODE=$?', text)
        self.assertIn('exit "$EXIT_CODE"', text)

    def test_run_rotate_uses_pub_yaw_and_timeout(self):
        text = (UTILS / "run_rotate.sh").read_text(encoding="utf-8")
        self.assertIn("pub_yaw.py", text)
        self.assertIn("timeout", text)

    def test_goal_sender_no_longer_rotates(self):
        text = (UTILS / "run_goal_sender.sh").read_text(encoding="utf-8")
        self.assertNotIn("pub_yaw.py", text)
        self.assertNotIn("PUB_YAW_DONE_FILE", text)

    def test_group_rotates_before_starting_goal_and_data_saver(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("run_rotate.sh", text)
        rotate_index = text.index("run_rotate.sh")
        save_index = text.index('CYCLE_WIN2="Save-')
        pub_index = text.index('CYCLE_WIN1="Pub-')
        self.assertLess(rotate_index, save_index)
        self.assertLess(save_index, pub_index)
        self.assertIn("rotation.log", text)
        self.assertNotIn("PUB_YAW_DONE_FILE", text)

    def test_goal_sender_times_out_waiting_for_data_saver(self):
        text = (UTILS / "run_goal_sender.sh").read_text(encoding="utf-8")
        self.assertIn("wait_for_data_saver", text)
        self.assertNotIn(
            'while [ ! -f "$DATA_SAVER_READY_FILE" ]; do sleep 0.2; done',
            text,
        )

    def test_pub_goal_uses_stall_watchdog_and_failure_record(self):
        text = (COLLECTION / "tools/data_collection/pub_goal.py").read_text(
            encoding="utf-8")
        self.assertIn("watchdog_from_env", text)
        self.assertIn("GOAL_UNREACHABLE_EXIT", text)
        self.assertIn("record_target_failure", text)
        self.assertIn("failure_position", text)
        self.assertIn("goal_stalled", text)

    def test_targets_generator_uses_failure_exclusions(self):
        text = (UTILS / "targets_generator.sh").read_text(encoding="utf-8")
        self.assertIn("--exclude-file", text)
        self.assertIn("TARGET_FAILURE_FILE", text)

    def test_scene_archives_partial_group_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collection = root / "pipelines/scene2data"
            runtime = collection / "runtime"
            utils = runtime / "utils"
            configs = collection / "configs"
            for path in (utils, runtime, configs):
                path.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(COLLECT_SCENE, runtime / "scene.sh")
            shutil.copyfile(
                REPO_ROOT / "pipelines/scene2data/config.sh",
                collection / "config.sh")
            for name in ("config_loader.py", "collection_config.py",
                         "read_config.py", "record_status.sh"):
                shutil.copyfile(UTILS / name, utils / name)
            state_tools = collection / "tools" / "data_collection"
            state_tools.mkdir(parents=True, exist_ok=True)
            for name in ("scene_state.py", "sample_layout.py", "sample_summary.py"):
                shutil.copyfile(
                    REPO_ROOT / "pipelines/scene2data/tools/data_collection" / name,
                    state_tools / name)
            manager_tools = collection / "tools" / "data_manager"
            manager_tools.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(
                REPO_ROOT / "pipelines/scene2data/tools/data_manager/records_generator.py",
                manager_tools / "records_generator.py")

            scene_dir = root / "datasets/InteriorGS/scene_a"
            scene_dir.mkdir(parents=True)
            output = root / "output"
            group_results = root / "group_results"
            (configs / "base.yaml").write_text(textwrap.dedent(f"""
                profile: zero-foundry-collection
                container: {{name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data, renderer_image: robokit:latest}}
                paths: {{datasets_dir: "{root / 'datasets'}", data_output_dir: "{output}"}}
                dataset: {{name: InteriorGS, target_scene: "", target_type: point}}
                preprocess:
                  denoise: {{max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}}
                collection: {{max_scenes: 1, lidar_render_enabled: true}}
                task: {{groups: 1, targets: 2}}
            """), encoding="utf-8")

            (utils / "targets_generator.sh").write_text(
                "#!/bin/bash\n"
                'mkdir -p "$4"\n'
                "printf 'Group 1\\n0 0 1.5 0 0 0 0\\n"
                "1 0 1.5 0.2 0.2 0 0\\n"
                "2 0 1.5 0.2 0.2 0 0\\n' > \"$4/all_tasks.txt\"\n",
                encoding="utf-8")
            group_stub = runtime / "group.sh"
            group_stub.write_text(
                "#!/bin/bash\n"
                'source "$(dirname "$0")/../config.sh"\n'
                'temp="${TEMP_DIR:-$COLLECTION_ROOT/temp}"\n'
                'printf \'%s\\n\' "${GROUP_ID:-}" > "$GROUP_ENV_FILE"\n'
                'mkdir -p "$temp/collect_data/1" "$temp/collect_data/2"\n'
                "echo '{\"schema\":\"zero-foundry/sample-v1\","
                "\"status\":\"ok\",\"frames\":10,\"rgb_frames\":0,"
                "\"depth_frames\":10,\"record_color\":0,"
                "\"record_depth\":1,\"exit_code\":0,"
                "\"group_id\":\"1\",\"target_index\":1,"
                "\"sequence_id\":\"group_001_target_001\"}' "
                '> "$temp/collect_data/1/record.json"\n'
                "echo '{\"status\":\"failed\",\"frames\":3}' "
                '> "$temp/collect_data/2/record.json"\n'
                'rm -rf "$temp/collect_data/2"\n'
                'echo goal_unreachable > "$temp/group_failure_reason"\n'
                "exit 7\n",
                encoding="utf-8")
            group_stub.chmod(0o755)
            (utils / "data_manager.sh").write_text(
                "#!/bin/bash\n"
                'src=""; dst=""\n'
                'while [ $# -gt 0 ]; do\n'
                '  case "$1" in\n'
                '    --source-dir) src="$2"; shift 2;;\n'
                '    --target-dir) dst="$2"; shift 2;;\n'
                '    *) shift;;\n'
                '  esac\n'
                'done\n'
                "python3 - \"$src\" \"$dst\" <<'PY'\n"
                "import json, shutil, sys\n"
                "from pathlib import Path\n"
                "src, dst = Path(sys.argv[1]), Path(sys.argv[2])\n"
                "for child in sorted(src.iterdir()):\n"
                "    if not child.is_dir() or not child.name.isdigit():\n"
                "        continue\n"
                "    record = json.loads((child / 'record.json').read_text(encoding='utf-8'))\n"
                "    if record.get('status') != 'ok':\n"
                "        continue\n"
                "    shutil.copytree(child, dst / record['sequence_id'])\n"
                "PY\n"
                "exit 0\n",
                encoding="utf-8")
            env = os.environ.copy()
            env.update({
                "COLLECTION_CONFIG": str(configs / "base.yaml"),
                "GROUP_RESULT_DIR": str(group_results),
                "GROUP_ENV_FILE": str(root / "group_env.txt"),
                "PATH": str(REPO_ROOT / "pipelines/scene2data/.venv/bin")
                        + os.pathsep + env.get("PATH", ""),
            })
            env.pop("GROUP_ID", None)
            result = subprocess.run(
                ["bash", str(runtime / "scene.sh"),
                 str(root), str(scene_dir), str(output),
                 "point", "LOOK_FORWARD", "1", "2", "1"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1,
                             result.stdout + result.stderr)
            sample_root = output / "InteriorGS/scene_a"
            first = sample_root / "group_001_target_001"
            self.assertTrue((first / "record.json").is_file())
            self.assertFalse((sample_root / "group_001_target_002").exists())
            group_result = group_results / "group_1.json"
            self.assertTrue(group_result.is_file())
            payload = json.loads(
                group_result.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "partial")
            self.assertEqual(payload["actual_samples"], 1)
            self.assertEqual(payload["reason"], "goal_unreachable")
            self.assertEqual(
                (root / "group_env.txt").read_text(encoding="utf-8").strip(),
                "1")

            state_path = output / "InteriorGS/scene_a/states.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            point_state = state["collections"]["point"]
            self.assertEqual(point_state["status"], "partial")
            self.assertEqual(point_state["exit_code"], 1)
            self.assertEqual(point_state["target_groups_num"], 1)

            records = json.loads(
                (output / "InteriorGS/scene_a/records.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(records["schema"],
                             "zero-foundry/scene-records-v2")
            self.assertEqual(records["target_count"], 1)
            self.assertEqual(records["published_count"], 1)
            self.assertEqual(records["samples"][0]["path"],
                             "group_001_target_001")

    def test_collect_scene_counts_published_samples(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn("count-published", text)
        self.assertIn("record_status.sh", text)
        self.assertIn("incomplete_samples", text)
        self.assertNotIn("saver_result.json", text)
        self.assertNotIn('-name data.csv', text)

    def test_collect_scene_counts_interactive_samples(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn('--group-id "$GROUP_ID"', text)
        self.assertIn("--layout flat", text)

    def test_collect_scene_does_not_stage_scene_plans(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertNotIn("stage_scene_plans", text)
        self.assertNotIn("trim_uncollected_groups", text)
        self.assertNotIn('$SAVE_SCENE_DIR/scene_plans', text)

    def test_manager_rejects_config_outside_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside.yaml"
            outside.write_text(
                (REPO_ROOT / "pipelines/scene2data/configs/base.yaml").read_text(
                    encoding="utf-8"),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["COLLECTION_CONFIG"] = str(outside)
            result = subprocess.run(
                ["bash", str(MANAGER), "all"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("configs", result.stderr)

    def test_scene_has_no_wam_export(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertNotIn("build_wam_dataset.sh", text)
        self.assertNotIn("run_wam_export", text)

    def test_group_has_no_wam_wait(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertNotIn("wait_wam_recordings_closed", text)
        self.assertNotIn("WAM_RECORD", text)

    def test_scheduler_has_no_wam_export(self):
        path = COLLECTION / "tools/batch_collection/scheduler.py"
        self.assertNotIn("wam_export", path.read_text(encoding="utf-8"))

    def test_group_uses_record_and_sibling_cycle_done(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertNotIn("saver_result.json", text)
        self.assertIn("collect_data/*.cycle_done", text)
        self.assertIn("record.json", text)
        self.assertIn('record_is_ok "$RECORD_FILE"', text)

    def test_group_exports_collection_identity(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn('export COLLECTION_GROUP_ID="$GROUP_ID"', text)
        self.assertIn('export COLLECTION_GROUP_ID="${GROUP_ID:-continuous}"',
                      text)
        self.assertIn(
            'TARGET_INDEX=$((cycle + TARGET_INDEX_OFFSET))', text)
        self.assertIn('export COLLECTION_TARGET_INDEX="$TARGET_INDEX"', text)
        self.assertIn('export COLLECTION_TARGET_INDEX=""', text)
        self.assertIn("NAV_TARGET_INDEX=$TARGET_INDEX", text)
        self.assertIn('export TARGET_SCENE_NAME="$SCENE_NAME"', text)
        self.assertIn("COLLECTION_RENDERER", text)
        self.assertIn("COLLECTION_SIMULATOR", text)

    def test_pub_goal_failure_uses_collection_identity(self):
        text = (COLLECTION / "tools/data_collection/pub_goal.py").read_text(
            encoding="utf-8")
        self.assertIn('os.environ.get("TARGET_SCENE_NAME"', text)
        self.assertIn('os.environ.get("COLLECTION_GROUP_ID"', text)
        self.assertNotIn("WAM_", text)

    def test_v_cmd_reaches_entry_points(self):
        for path in (SCENE, ATTEMPT_ENTRY, RUN_ATTEMPT):
            text = path.read_text(encoding="utf-8")
            self.assertIn("V_CMD_MPS", text, str(path))

    def test_collect_dataset_selects_runtime_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collection = root / "pipelines/scene2data"
            runtime = collection / "runtime"
            utils = runtime / "utils"
            configs = collection / "configs"
            for path in (utils, runtime, configs):
                path.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(
                COLLECT_DATASET,
                runtime / "dataset.sh",
            )
            shutil.copyfile(
                REPO_ROOT / "pipelines/scene2data/config.sh",
                collection / "config.sh",
            )
            for name in ("config_loader.py", "collection_config.py",
                         "read_config.py", "record_status.sh"):
                shutil.copyfile(UTILS / name, utils / name)
            state_tools = collection / "tools" / "data_collection"
            state_tools.mkdir(parents=True, exist_ok=True)
            for name in ("scene_state.py", "sample_layout.py",
                         "sample_summary.py"):
                shutil.copyfile(
                    REPO_ROOT / "pipelines/scene2data/tools/data_collection"
                    / name,
                    state_tools / name)
            datasets = root / "datasets"
            for scene in ("scene_a", "scene_b"):
                (datasets / "InteriorGS" / scene / "output").mkdir(parents=True)
            (configs / "base.yaml").write_text(textwrap.dedent(f"""
                profile: zero-foundry-collection
                container: {{name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data-legacy, renderer_image: robokit:latest}}
                paths: {{datasets_dir: "{datasets}", data_output_dir: ""}}
                dataset: {{name: InteriorGS, target_scene: "", target_type: point}}
                preprocess:
                  denoise: {{max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}}
                collection: {{max_scenes: 10, lidar_render_enabled: true}}
                task: {{groups: 1, targets: 1}}
            """), encoding="utf-8")
            (utils / "data_manager.sh").write_text(
                "#!/bin/bash\nexit 0\n", encoding="utf-8")
            scene_log = root / "selected_scenes.log"
            collect_scene_stub = runtime / "scene.sh"
            collect_scene_stub.write_text(
                "#!/bin/bash\n"
                'printf "%s\\n" "$2" >> "$SCENE_LOG"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            collect_scene_stub.chmod(0o755)
            env = os.environ.copy()
            env.update({
                "COLLECTION_CONFIG": str(configs / "base.yaml"),
                "TARGET_SCENE_NAME": "scene_b",
                "MAX_SCENES_NUM": "1",
                "SCENE_LOG": str(scene_log),
            })
            result = subprocess.run(
                ["bash", str(runtime / "dataset.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                scene_log.read_text(encoding="utf-8").splitlines(),
                [str(datasets / "InteriorGS" / "scene_b")],
            )


    def _prepare_partial_scene_fixture(self, root):
        collection = root / "pipelines/scene2data"
        runtime = collection / "runtime"
        utils = runtime / "utils"
        configs = collection / "configs"
        for path in (utils, runtime, configs):
            path.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(COLLECT_DATASET, runtime / "dataset.sh")
        shutil.copyfile(
            REPO_ROOT / "pipelines/scene2data/config.sh",
            collection / "config.sh")
        for name in ("config_loader.py", "collection_config.py",
                     "read_config.py", "record_status.sh"):
            shutil.copyfile(UTILS / name, utils / name)
        state_tools = collection / "tools" / "data_collection"
        state_tools.mkdir(parents=True, exist_ok=True)
        for name in ("scene_state.py", "sample_layout.py", "sample_summary.py"):
            shutil.copyfile(
                REPO_ROOT / "pipelines/scene2data/tools/data_collection" / name,
                state_tools / name)

        datasets = root / "datasets"
        scene = datasets / "InteriorGS" / "scene_a"
        (scene / "output").mkdir(parents=True)
        output = root / "output"
        scene_data = output / "InteriorGS" / "scene_a"
        for index, position in ((1, (1.0, 2.0, 3.0)),
                                (2, (4.0, 5.0, 6.0))):
            target = scene_data / f"group_001_target_{index:03d}"
            target.mkdir(parents=True)
            (target / "record.json").write_text(json.dumps({
                "schema": "zero-foundry/sample-v1",
                "status": "ok", "exit_code": 0,
                "group_id": "1", "target_index": index,
                "sequence_id": target.name,
            }), encoding="utf-8")
            np.savez(
                target / "trajectory.npz",
                p=np.tile(np.asarray(position, dtype=np.float32), (2, 1)),
                v=np.zeros((2, 3), dtype=np.float32),
                a=np.zeros((2, 3), dtype=np.float32),
                j=np.zeros((2, 3), dtype=np.float32),
                q=np.tile(np.array([1.0, 0.0, 0.0, 0.0],
                                   dtype=np.float32), (2, 1)),
            )
        state_dir = scene_data
        (state_dir / "states.json").write_text(json.dumps({
            "schema": "zero-foundry/scene-state-v1",
            "dataset": "InteriorGS",
            "scene": "scene_a",
            "collections": {
                "point": {
                    "status": "partial", "exit_code": 1,
                    "target_groups_num": 1, "updated_at": "now",
                    "failed_targets": [],
                }
            },
        }), encoding="utf-8")

        (configs / "base.yaml").write_text(textwrap.dedent(f"""
            profile: zero-foundry-collection
            container: {{name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data, renderer_image: robokit:latest}}
            paths: {{datasets_dir: "{datasets}", data_output_dir: "{output}"}}
            dataset: {{name: InteriorGS, target_scene: "scene_a", target_type: point}}
            preprocess:
              denoise: {{max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}}
            collection: {{max_scenes: 1, lidar_render_enabled: true}}
            task: {{groups: 1, targets: 5}}
        """), encoding="utf-8")
        return runtime, configs

    def _partial_scene_env(self, configs, scene_log, env_log, call_count):
        env = os.environ.copy()
        env.update({
            "COLLECTION_CONFIG": str(configs / "base.yaml"),
            "MAX_SCENES_NUM": "1",
            "SCENE_LOG": str(scene_log),
            "ENV_LOG": str(env_log),
            "CALL_COUNT": str(call_count),
            "PATH": str(REPO_ROOT / "pipelines/scene2data/.venv/bin")
                    + os.pathsep + env.get("PATH", ""),
        })
        return env

    def test_collect_dataset_resumes_partial_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime, configs = self._prepare_partial_scene_fixture(root)
            scene_log = root / "scene_args.log"
            env_log = root / "scene_env.log"
            scene_stub = runtime / "scene.sh"
            scene_stub.write_text(
                "#!/bin/bash\n"
                'printf "%s %s %s\\n" "$6" "$7" "$8" > "$SCENE_LOG"\n'
                'printf "%s|%s|%s|%s|%s|%s\\n" '
                '"$RESUME_GROUP_ID" "$TARGET_INDEX_OFFSET" '
                '"$RESUME_EXISTING_TARGETS" "$RESUME_TOTAL_TARGETS" '
                '"$RESUME_TARGET_GROUPS_NUM" "$TARGET_START_POSE" '
                '> "$ENV_LOG"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            scene_stub.chmod(0o755)

            env = self._partial_scene_env(
                configs, scene_log, env_log, root / "scene_calls")
            result = subprocess.run(
                ["bash", str(runtime / "dataset.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertEqual(
                scene_log.read_text(encoding="utf-8").strip(), "1 3 1")
            self.assertEqual(
                env_log.read_text(encoding="utf-8").strip(),
                "1|2|2|5|1|4.0 5.0 6.0 0.0")

    def test_collect_dataset_retries_partial_scene_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime, configs = self._prepare_partial_scene_fixture(root)
            scene_log = root / "scene_args.log"
            env_log = root / "scene_env.log"
            call_count = root / "scene_calls"
            scene_stub = runtime / "scene.sh"
            scene_stub.write_text(
                "#!/bin/bash\n"
                'count=0; [ -f "$CALL_COUNT" ] && count=$(cat "$CALL_COUNT")\n'
                'count=$((count + 1)); echo $count > "$CALL_COUNT"\n'
                'printf "%s %s %s\\n" "$6" "$7" "$8" >> "$SCENE_LOG"\n'
                'printf "%s|%s|%s|%s|%s|%s\\n" '
                '"$RESUME_GROUP_ID" "$TARGET_INDEX_OFFSET" '
                '"$RESUME_EXISTING_TARGETS" "$RESUME_TOTAL_TARGETS" '
                '"$RESUME_TARGET_GROUPS_NUM" "$TARGET_START_POSE" '
                '>> "$ENV_LOG"\n'
                'if [ "$count" -eq 1 ]; then exit 1; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            scene_stub.chmod(0o755)

            env = self._partial_scene_env(
                configs, scene_log, env_log, call_count)
            env["SCENE_RETRY_BUDGET"] = "1"
            result = subprocess.run(
                ["bash", str(runtime / "dataset.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertEqual(
                call_count.read_text(encoding="utf-8").strip(), "2")
            self.assertEqual(
                scene_log.read_text(encoding="utf-8").splitlines(),
                ["1 3 1", "1 3 1"])
            self.assertEqual(
                env_log.read_text(encoding="utf-8").splitlines(),
                ["1|2|2|5|1|4.0 5.0 6.0 0.0",
                 "1|2|2|5|1|4.0 5.0 6.0 0.0"])

    def test_collect_dataset_retries_failed_scene_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime, configs = self._prepare_partial_scene_fixture(root)
            shutil.rmtree(root / "output")
            (root / "output" / "InteriorGS" / "scene_a"
             / "states.json").unlink(missing_ok=True)
            scene_log = root / "scene_args.log"
            env_log = root / "scene_env.log"
            call_count = root / "scene_calls"
            clean_log = root / "scene_clean.log"
            scene_stub = runtime / "scene.sh"
            scene_stub.write_text(
                "#!/bin/bash\n"
                'count=0; [ -f "$CALL_COUNT" ] && count=$(cat "$CALL_COUNT")\n'
                'count=$((count + 1)); echo $count > "$CALL_COUNT"\n'
                'printf "%s %s %s\\n" "$6" "$7" "$8" >> "$SCENE_LOG"\n'
                'if [ "$count" -eq 1 ]; then\n'
                '  mkdir -p "$DATA_OUTPUT_DIR/InteriorGS/scene_a/1/1"\n'
                '  exit 2\n'
                'fi\n'
                '[ ! -d "$DATA_OUTPUT_DIR/InteriorGS/scene_a/1" ] && '
                'echo cleaned > "$CLEAN_LOG"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            scene_stub.chmod(0o755)

            env = self._partial_scene_env(
                configs, scene_log, env_log, call_count)
            env["SCENE_RETRY_BUDGET"] = "1"
            env["CLEAN_LOG"] = str(clean_log)
            result = subprocess.run(
                ["bash", str(runtime / "dataset.sh")],
                env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertEqual(
                call_count.read_text(encoding="utf-8").strip(), "2")
            self.assertEqual(
                scene_log.read_text(encoding="utf-8").splitlines(),
                ["1 5 1", "1 5 1"])
            self.assertTrue(clean_log.exists())

    def test_collect_dataset_retry_budget_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime, configs = self._prepare_partial_scene_fixture(root)
            scene_log = root / "scene_args.log"
            env_log = root / "scene_env.log"
            call_count = root / "scene_calls"
            scene_stub = runtime / "scene.sh"
            scene_stub.write_text(
                "#!/bin/bash\n"
                'count=0; [ -f "$CALL_COUNT" ] && count=$(cat "$CALL_COUNT")\n'
                'count=$((count + 1)); echo $count > "$CALL_COUNT"\n'
                'printf "%s %s %s\\n" "$6" "$7" "$8" >> "$SCENE_LOG"\n'
                "exit 1\n",
                encoding="utf-8",
            )
            scene_stub.chmod(0o755)

            env = self._partial_scene_env(
                configs, scene_log, env_log, call_count)
            env["SCENE_RETRY_BUDGET"] = "1"
            result = subprocess.run(
                ["bash", str(runtime / "dataset.sh")],
                env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 1,
                             result.stdout + result.stderr)
            self.assertEqual(
                call_count.read_text(encoding="utf-8").strip(), "2")

    def test_collect_dataset_retry_budget_zero_disables_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime, configs = self._prepare_partial_scene_fixture(root)
            scene_log = root / "scene_args.log"
            env_log = root / "scene_env.log"
            call_count = root / "scene_calls"
            scene_stub = runtime / "scene.sh"
            scene_stub.write_text(
                "#!/bin/bash\n"
                'count=0; [ -f "$CALL_COUNT" ] && count=$(cat "$CALL_COUNT")\n'
                'count=$((count + 1)); echo $count > "$CALL_COUNT"\n'
                "exit 1\n",
                encoding="utf-8",
            )
            scene_stub.chmod(0o755)

            env = self._partial_scene_env(
                configs, scene_log, env_log, call_count)
            env["SCENE_RETRY_BUDGET"] = "0"
            result = subprocess.run(
                ["bash", str(runtime / "dataset.sh")],
                env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 1,
                             result.stdout + result.stderr)
            self.assertEqual(
                call_count.read_text(encoding="utf-8").strip(), "1")

    def test_run_attempt_writes_super_diagnostic_flag(self):
        text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn("SUPER_DIAGNOSTIC_LOG", text)

    def test_run_super_enables_optimizer_log_only_when_requested(self):
        text = RUN_SUPER.read_text(encoding="utf-8")
        self.assertIn("SUPER_DIAGNOSTIC_LOG", text)
        self.assertIn("print_optimizer_log", text)

    def test_super_diagnostic_logging_is_gated(self):
        fsm = (REPO_ROOT / "pipelines/scene2data/vendor/SUPER/src/super_planner/src/super_core/fsm.cpp").read_text(encoding="utf-8")
        planner = (REPO_ROOT / "pipelines/scene2data/vendor/SUPER/src/super_planner/src/super_core/super_planner.cpp").read_text(encoding="utf-8")
        self.assertIn("SUPER_DIAGNOSTIC_LOG", fsm)
        self.assertIn("effective_goal", fsm)
        self.assertIn("SUPER_DIAGNOSTIC_LOG", planner)
        self.assertIn("path_search", planner)

    def test_attempt_env_uses_container_attempt_dir(self):
        text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn("ATTEMPT_DIR=/workspace/attempt", text)

    def test_run_attempt_has_no_undefined_renderer_supervisor(self):
        text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertNotIn("stop_renderer_supervisor", text)


if __name__ == "__main__":
    unittest.main()
