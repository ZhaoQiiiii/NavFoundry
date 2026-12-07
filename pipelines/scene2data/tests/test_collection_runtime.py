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
COLLECT_DATASET = RUNTIME / "collect_dataset.sh"
COLLECT_GROUP = RUNTIME / "collect_group.sh"
ATTEMPT_ENTRY = UTILS / "attempt_entry.sh"
MANAGER = UTILS / "manager.sh"
SCENE = UTILS / "scene.sh"
RUN_ATTEMPT = UTILS / "run_attempt.sh"
RUN_SUPER = UTILS / "run_super.sh"
BATCH = UTILS / "batch.sh"
COLLECT_SCENE = RUNTIME / "collect_scene.sh"


class CollectionRuntimeTests(unittest.TestCase):
    def test_collect_dataset_sources_config_before_dataset_check(self):
        text = COLLECT_DATASET.read_text(encoding="utf-8")
        self.assertLess(
            text.index('source "$SCRIPT_DIR/../config.sh"'),
            text.index("数据集目录不存在"),
        )

    def test_collect_dataset_applies_runtime_max_scenes(self):
        text = COLLECT_DATASET.read_text(encoding="utf-8")
        self.assertIn(
            'MAX_SCENES_NUM="${ZW_MAX_SCENES_NUM:-$MAX_SCENES_NUM}"', text)

    def test_collect_group_applies_runtime_overrides(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn(
            'export LIDAR_RENDER_ENABLED="${ZW_LIDAR_RENDER_ENABLED:-$LIDAR_RENDER_ENABLED}"',
            text,
        )
        self.assertIn(
            'export VISUALIZATION_MODE="${ZW_VISUALIZATION_MODE:-$VISUALIZATION_MODE}"',
            text,
        )

    def test_collect_group_forwards_runtime_overrides_to_tmux(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("ZW_LIDAR_RENDER_ENABLED ZW_VISUALIZATION_MODE", text)
        self.assertIn("COLLECTION_CONFIG", text)

    def test_run_super_passes_configured_max_vel(self):
        text = RUN_SUPER.read_text(encoding="utf-8")
        self.assertIn('--max-vel "$MAX_VEL"', text)
        self.assertIn('MAX_VEL="${MAX_VEL:-3.0}"', text)

    def test_collect_group_uses_service_session(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn(
            'RENDERER_DIR="${ZW_RENDERER_DIR:-$(dirname "$TEMP_DIR")/renderer}"',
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
            "export ZW_LIDAR_RENDER_ENABLED='$LIDAR_RENDER_ENABLED'", text)

    def test_no_config_env_fallbacks_remain(self):
        cases = (
            (REPO_ROOT / "pipelines/scene2data/scripts/run_build.sh",
             'CONTAINER_NAME="${CONTAINER_NAME:-zero-foundry}"'),
            (UTILS / "batch.sh",
             'TARGET_SCENE="${TARGET_SCENE_NAME:-}"'),
            (UTILS / "batch.sh",
             '${LIDAR_RENDER_ENABLED:-True}'),
            (UTILS / "scene.sh",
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
        self.assertIn("ZW_LIDAR_RENDER_ENABLED", text)
        self.assertIn("ZW_VISUALIZATION_MODE", text)
        self.assertIn(
            'export ZW_RECORD_COLOR="${ZW_RECORD_COLOR:-True}"', text)
        self.assertIn(
            'export ZW_RECORD_DEPTH="${ZW_RECORD_DEPTH:-True}"', text)

    def test_scene_forwards_capture_flags(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn("export ZW_RECORD_COLOR='$RECORD_COLOR'", text)
        self.assertIn("export ZW_RECORD_DEPTH='$RECORD_DEPTH'", text)

    def test_collect_group_uses_capture_flags(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn(
            'export RECORD_COLOR="${ZW_RECORD_COLOR:-$RECORD_COLOR}"', text)
        self.assertIn(
            'export RECORD_DEPTH="${ZW_RECORD_DEPTH:-$RECORD_DEPTH}"', text)
        self.assertIn("ZW_RECORD_COLOR ZW_RECORD_DEPTH", text)

    def test_run_attempt_writes_capture_flags(self):
        text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn("ZW_RECORD_COLOR=", text)
        self.assertIn("ZW_RECORD_DEPTH=", text)

    def test_capture_fps_plumbing(self):
        attempt_text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn("ZW_CAPTURE_FPS", attempt_text)
        group_text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("CAPTURE_FPS", group_text)
        self.assertIn("ZW_CAPTURE_FPS", group_text)
        self.assertIn("export CAPTURE_FPS", group_text)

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
                runtime / "collect_dataset.sh",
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
            collect_scene_stub = runtime / "collect_scene.sh"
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
                "ZW_TARGET_SCENE_NAME": "scene_b",
                "ZW_MAX_SCENES_NUM": "1",
                "SCENE_LOG": str(scene_log),
            })
            result = subprocess.run(
                ["bash", str(runtime / "collect_dataset.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                scene_log.read_text(encoding="utf-8").splitlines(),
                [str(datasets / "InteriorGS" / "scene_b")],
            )


if __name__ == "__main__":
    unittest.main()
