import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
COLLECTION = REPO_ROOT / "pipelines/scene2data"
SCRIPTS = COLLECTION / "scripts"
RUNTIME = COLLECTION / "runtime"
UTILS = RUNTIME / "utils"
COLLECT_DATASET = RUNTIME / "dataset.sh"
COLLECT_GROUP = RUNTIME / "group.sh"
ATTEMPT_ENTRY = UTILS / "attempt_entry.sh"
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
        self.assertIn("for scene_dir in $READY/*;", manager_text)
        self.assertNotIn("$READY/*/$TARGET_TYPE", manager_text)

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
            'write_group_result "$GROUP_ID" complete "$TARGET_FILES" '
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

    def test_collect_dataset_cleans_raw_after_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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
                         "read_config.py"):
                shutil.copyfile(UTILS / name, utils / name)
            datasets = root / "datasets"
            (datasets / "InteriorGS" / "scene_a" / "output").mkdir(
                parents=True)
            output = root / "output"
            (configs / "base.yaml").write_text(textwrap.dedent(f"""
                profile: zero-foundry-collection
                container: {{name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data, renderer_image: robokit:latest}}
                paths: {{datasets_dir: "{datasets}", data_output_dir: "{output}"}}
                dataset: {{name: InteriorGS, target_scene: "", target_type: point}}
                preprocess:
                  denoise: {{max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}}
                collection: {{max_scenes: 1, lidar_render_enabled: true}}
                task: {{groups: 1, targets: 1}}
                wam_export: {{enabled: true, clean_raw_after_export: true}}
            """), encoding="utf-8")
            (utils / "data_manager.sh").write_text(
                "#!/bin/bash\nexit 0\n", encoding="utf-8")
            collect_scene = runtime / "scene.sh"
            collect_scene.write_text(
                "#!/bin/bash\n"
                'mkdir -p "$3/InteriorGS/scene_a/1/1"\n'
                'touch "$3/InteriorGS/scene_a/1/1/state.npy"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            collect_scene.chmod(0o755)
            env = os.environ.copy()
            env.update({
                "COLLECTION_CONFIG": str(configs / "base.yaml"),
                "TARGET_SCENE_NAME": "scene_a",
                "MAX_SCENES_NUM": "1",
            })
            result = subprocess.run(
                ["bash", str(runtime / "dataset.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertFalse(
                (output / "staging/InteriorGS/scene_a").exists())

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

    def test_pub_goal_uses_stall_watchdog_and_failure_record(self):
        text = (COLLECTION / "tools/data_collection/pub_goal.py").read_text(
            encoding="utf-8")
        self.assertIn("watchdog_from_env", text)
        self.assertIn("GOAL_UNREACHABLE_EXIT", text)
        self.assertIn("record_target_failure", text)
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
                         "read_config.py"):
                shutil.copyfile(UTILS / name, utils / name)

            scene_dir = root / "datasets/InteriorGS/scene_a"
            scene_dir.mkdir(parents=True)
            staging = root / "staging"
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
                wam_export: {{enabled: false}}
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
                'mkdir -p "$temp/collect_data/1" "$temp/collect_data/2"\n'
                "echo '{\"status\":\"ok\",\"frames\":10}' "
                '> "$temp/collect_data/1/saver_result.json"\n'
                "echo '{\"status\":\"failed\",\"frames\":3}' "
                '> "$temp/collect_data/2/saver_result.json"\n'
                'rm -rf "$temp/collect_data/2"\n'
                'echo goal_unreachable > "$temp/group_failure_reason"\n'
                "exit 7\n",
                encoding="utf-8")
            group_stub.chmod(0o755)
            (utils / "data_manager.sh").write_text(
                "#!/bin/bash\n"
                'src="$3"; dst="$5"\n'
                'mkdir -p "$dst/1"\n'
                'i=1\n'
                'for d in "$src"/*; do\n'
                '  [ -d "$d" ] || continue\n'
                '  [[ "$(basename "$d")" =~ ^[0-9]+$ ]] || continue\n'
                '  cp -r "$d" "$dst/1/$i"\n'
                '  i=$((i + 1))\n'
                'done\n'
                "exit 0\n",
                encoding="utf-8")
            env = os.environ.copy()
            env.update({
                "COLLECTION_CONFIG": str(configs / "base.yaml"),
                "GROUP_RESULT_DIR": str(group_results),
            })
            result = subprocess.run(
                ["bash", str(runtime / "scene.sh"),
                 str(root), str(scene_dir), str(staging),
                 "point", "LOOK_FORWARD", "1", "2", "1"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1,
                             result.stdout + result.stderr)
            sample_root = staging / "InteriorGS/scene_a/1"
            self.assertTrue((sample_root / "1/saver_result.json").is_file())
            self.assertFalse((sample_root / "2").exists())
            group_result = group_results / "group_1.json"
            self.assertTrue(group_result.is_file())
            payload = json.loads(
                group_result.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "partial")
            self.assertEqual(payload["actual_samples"], 1)
            self.assertEqual(payload["reason"], "goal_unreachable")

    def test_collect_scene_counts_published_samples(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn('saver_result.json', text)
        self.assertIn('payload.get("status") == "ok"', text)
        self.assertIn("incomplete_samples", text)
        self.assertNotIn('-name data.csv', text)

    def test_collect_scene_counts_interactive_samples(self):
        text = COLLECT_SCENE.read_text(encoding="utf-8")
        self.assertIn('"$SAVE_SCENE_DIR/$GROUP_ID"', text)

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
            for name in ("config_loader.py", "collection_config.py", "read_config.py"):
                shutil.copyfile(UTILS / name, utils / name)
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


if __name__ == "__main__":
    unittest.main()
