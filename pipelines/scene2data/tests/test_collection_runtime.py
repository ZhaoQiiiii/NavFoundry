import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "pipelines/scene2data/scripts"
COLLECT_DATASET = SCRIPTS / "container/collect_dataset.sh"
COLLECT_GROUP = SCRIPTS / "container/collect_group.sh"
ATTEMPT_ENTRY = SCRIPTS / "container/attempt_entry.sh"
MANAGER = SCRIPTS / "cli/manager.sh"
SCENE = SCRIPTS / "cli/scene.sh"
RUN_ATTEMPT = SCRIPTS / "host/run_attempt.sh"


class CollectionRuntimeTests(unittest.TestCase):
    def test_collect_dataset_sources_config_before_dataset_check(self):
        text = COLLECT_DATASET.read_text(encoding="utf-8")
        self.assertLess(
            text.index('source "$SCRIPT_DIR/../../config.sh"'),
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

    def test_collect_group_uses_renderer_sidecar_control_files(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn('RENDERER_CONTROL_DIR="$TEMP_DIR/renderer_control"', text)
        for key in ("token=", "scene_dir=", "ros_master_uri=", "ros_ip=",
                    "lidar=", "log_dir="):
            self.assertIn(key, text)
        self.assertIn('"$RENDERER_CONTROL_DIR/ready"', text)
        self.assertIn('"$RENDERER_CONTROL_DIR/stop"', text)
        self.assertIn('"$RENDERER_CONTROL_DIR/stopped"', text)
        self.assertIn("exit 5", text)

    def test_collect_group_no_longer_launches_inprocess_renderers(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertNotIn("run_gsplat_render.sh", text)
        self.assertNotIn("run_lidar_render.sh", text)

    def test_scene_starts_and_stops_renderer_supervisor(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn('host/renderer_sidecar.sh" supervise', text)
        self.assertIn('--container "$CONTAINER_NAME"', text)
        self.assertIn('--renderer-image "$CONTAINER_RENDERER_IMAGE"', text)
        self.assertIn('--mount-map "/workspace/ZeroFoundry=$REPO_ROOT"', text)
        self.assertIn("RENDERER_SUPERVISOR_PID", text)
        self.assertLess(
            text.index('kill "$RENDERER_SUPERVISOR_PID"'),
            text.index('host/container.sh" stop'),
        )

    def test_run_attempt_starts_and_stops_renderer_supervisor(self):
        text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn('host/renderer_sidecar.sh" supervise', text)
        self.assertIn('--container "$CONTAINER"', text)
        self.assertIn('--gpu "$GPU"', text)
        self.assertIn('--mount-map "/workspace/attempt=$ATTEMPT_DIR"', text)
        self.assertIn("RENDERER_SUPERVISOR_PID", text)
        self.assertLess(
            text.index('kill "$RENDERER_SUPERVISOR_PID"'),
            text.index('docker rm -f "$CONTAINER"'),
        )

    def test_scene_forwards_lidar_runtime_override(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn(
            "export ZW_LIDAR_RENDER_ENABLED='$LIDAR_RENDER_ENABLED'", text)

    def test_no_config_env_fallbacks_remain(self):
        cases = (
            (REPO_ROOT / "pipelines/scene2data/scripts/run_build.sh",
             'CONTAINER_NAME="${CONTAINER_NAME:-zero-foundry}"'),
            (SCRIPTS / "cli/batch.sh",
             'TARGET_SCENE="${TARGET_SCENE_NAME:-}"'),
            (SCRIPTS / "cli/batch.sh",
             '${LIDAR_RENDER_ENABLED:-True}'),
            (SCRIPTS / "cli/scene.sh",
             '${LIDAR_RENDER_ENABLED:-True}'),
            (SCRIPTS / "container/run_super.sh",
             '${LIDAR_RENDER_ENABLED:-False}'),
            (SCRIPTS / "container/run_rviz.sh",
             '${VISUALIZATION_MODE:-local}'),
            (SCRIPTS / "container/collect_group.sh",
             '${LIDAR_RENDER_ENABLED:-False}'),
        )
        for path, token in cases:
            self.assertNotIn(token, path.read_text(encoding="utf-8"), str(path))

    def test_attempt_entry_exports_runtime_overrides(self):
        text = ATTEMPT_ENTRY.read_text(encoding="utf-8")
        self.assertIn("ZW_LIDAR_RENDER_ENABLED", text)
        self.assertIn("ZW_VISUALIZATION_MODE", text)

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
            scripts = collection / "scripts"
            container = scripts / "container"
            shared = scripts / "shared"
            lib = scripts / "lib"
            configs = collection / "configs"
            for path in (container, shared, lib, configs):
                path.mkdir(parents=True)
            shutil.copyfile(
                SCRIPTS / "container/collect_dataset.sh",
                container / "collect_dataset.sh",
            )
            shutil.copyfile(
                REPO_ROOT / "pipelines/scene2data/config.sh",
                collection / "config.sh",
            )
            for name in ("config_loader.py", "collection_config.py", "read_config.py"):
                shutil.copyfile(SCRIPTS / "lib" / name, lib / name)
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
                task: {{groups: 1, executions: 1, targets: 1}}
            """), encoding="utf-8")
            (shared / "data_manager.sh").write_text(
                "#!/bin/bash\nexit 0\n", encoding="utf-8")
            scene_log = root / "selected_scenes.log"
            collect_scene_stub = container / "collect_scene.sh"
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
                ["bash", str(container / "collect_dataset.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                scene_log.read_text(encoding="utf-8").splitlines(),
                [str(datasets / "InteriorGS" / "scene_b")],
            )


if __name__ == "__main__":
    unittest.main()
