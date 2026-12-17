import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "runtime" / "utils"
sys.path.insert(0, str(LIB))

from collection_config import (  # noqa: E402
    ConfigError, emit_shell, load_collection_config, validate_config,
)

MINIMAL = """
profile: zero-foundry-collection
container: {name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data-legacy, renderer_image: robokit:latest}
paths: {datasets_dir: /data/ds, data_output_dir: ""}
dataset: {name: InteriorGS, target_scene: "", target_type: point}
preprocess:
  denoise: {max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}
collection: {max_scenes: 10, lidar_render_enabled: true}
task: {groups: 10, targets: 5}
"""


class CollectionConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_config(self, name="base.yaml", text=None):
        path = self.root / name
        path.write_text(
            textwrap.dedent(text if text is not None else MINIMAL),
            encoding="utf-8",
        )
        return path

    def test_minimal_config_emits_expected_shell(self):
        merged, sources = load_collection_config(self.write_config())
        text = "\n".join(emit_shell(merged))
        self.assertIn("export CFG_CONTAINER_NAME=zero-foundry", text)
        self.assertIn("export CFG_CONTAINER_IMAGE=zero-foundry:scene2data-legacy", text)
        self.assertIn("export CFG_CONTAINER_RENDERER_IMAGE=robokit:latest", text)
        self.assertIn("export CFG_DATASETS_DIR=/data/ds", text)
        self.assertIn("export CFG_TARGET_TYPE=point", text)
        self.assertIn("export CFG_LIDAR_RENDER_ENABLED=True", text)
        self.assertIn("export CFG_TASK_GROUPS_NUM=10", text)

    def test_renderer_image_required(self):
        path = self.write_config(
            text=MINIMAL.replace(", renderer_image: robokit:latest", ""))
        with self.assertRaisesRegex(
                ConfigError, "collection_config_missing: container.renderer_image"):
            load_collection_config(path)

    def test_unknown_key_rejected(self):
        path = self.write_config(text=MINIMAL + "typo: 1\n")
        with self.assertRaisesRegex(ConfigError, "collection_config_unknown_key"):
            load_collection_config(path)

    def test_task_executions_is_rejected(self):
        text = MINIMAL.replace(
            "task: {groups: 10, targets: 5}",
            "task: {groups: 10, executions: 3, targets: 5}",
        )
        path = self.write_config(text=text)
        with self.assertRaisesRegex(
                ConfigError, "collection_config_unknown_key: task.executions"):
            load_collection_config(path)

    def test_emit_shell_has_no_execution_count(self):
        config, _ = load_collection_config(self.write_config())
        self.assertNotIn("EXECUTIONS_NUM", "\n".join(emit_shell(config)))

    def test_schema_version_is_unknown(self):
        path = self.write_config(
            text=MINIMAL + "schema_version: zero-foundry-collection-v1\n")
        with self.assertRaisesRegex(ConfigError, "collection_config_unknown_key"):
            load_collection_config(path)

    def test_missing_identity_rejected(self):
        path = self.write_config(text="dataset: {name: X, target_type: point}\n")
        with self.assertRaisesRegex(ConfigError, "missing_config_identity"):
            load_collection_config(path)

    def test_invalid_target_type_rejected(self):
        path = self.write_config(
            text=MINIMAL.replace("target_type: point", "target_type: nope"))
        with self.assertRaisesRegex(ConfigError, "collection_config_invalid_target_type"):
            load_collection_config(path)

    def test_discrete_target_type_requires_targets(self):
        path = self.write_config(text=MINIMAL.replace(", targets: 5", ""))
        with self.assertRaisesRegex(ConfigError, "collection_config_targets_required"):
            load_collection_config(path)

    def test_datasets_dir_must_be_absolute(self):
        path = self.write_config(text=MINIMAL.replace("/data/ds", "data/ds"))
        with self.assertRaisesRegex(ConfigError, "collection_config_datasets_dir_absolute"):
            load_collection_config(path)

    def test_relative_data_output_dir_resolves_from_config_dir(self):
        path = self.write_config(
            text=MINIMAL.replace('data_output_dir: ""', "data_output_dir: out"))
        merged, _ = load_collection_config(path)
        self.assertEqual(merged["paths"]["data_output_dir"], str(self.root / "out"))

    def test_env_does_not_override_yaml(self):
        path = self.write_config()
        env = os.environ.copy()
        env["DATASETS_DIR"] = "/tmp/should-be-ignored"
        result = subprocess.run(
            [sys.executable, str(LIB / "read_config.py"), str(path)],
            env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("export CFG_DATASETS_DIR=/data/ds", result.stdout)
        self.assertNotIn("/tmp/should-be-ignored", result.stdout)

    def test_shell_values_are_quoted(self):
        path = self.write_config(
            text=MINIMAL.replace("/data/ds", "/data/ds with space"))
        merged, _ = load_collection_config(path)
        self.assertIn("export CFG_DATASETS_DIR='/data/ds with space'",
                      "\n".join(emit_shell(merged)))

    def test_unquoted_off_is_accepted(self):
        path = self.write_config(
            text=MINIMAL.replace('visualization_mode: "off"',
                                 "visualization_mode: off"))
        merged, _ = load_collection_config(path)
        self.assertEqual(merged["container"]["visualization_mode"], "off")

    def test_max_vel_defaults_to_document_lower_bound(self):
        merged, _ = load_collection_config(self.write_config())
        self.assertEqual(merged["collection"]["max_vel"], 3.0)
        self.assertIn("export CFG_MAX_VEL=3.0", "\n".join(emit_shell(merged)))

    def test_max_vel_override_is_emitted(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "lidar_render_enabled: true}",
                "lidar_render_enabled: true, max_vel: 2.0}"))
        merged, _ = load_collection_config(path)
        self.assertEqual(merged["collection"]["max_vel"], 2.0)
        self.assertIn("export CFG_MAX_VEL=2.0", "\n".join(emit_shell(merged)))

    def test_invalid_max_vel_rejected(self):
        for value in ("0", "-1", "fast", ".nan"):
            with self.subTest(value=value):
                path = self.write_config(
                    text=MINIMAL.replace(
                        "lidar_render_enabled: true}",
                        "lidar_render_enabled: true, max_vel: %s}" % value))
                with self.assertRaisesRegex(
                        ConfigError, "collection.max_vel"):
                    load_collection_config(path)

    def test_capture_flags_default_to_true(self):
        merged, _ = load_collection_config(self.write_config())
        self.assertIs(merged["collection"]["record_color"], True)
        self.assertIs(merged["collection"]["record_depth"], True)
        text = "\n".join(emit_shell(merged))
        self.assertIn("export CFG_RECORD_COLOR=True", text)
        self.assertIn("export CFG_RECORD_DEPTH=True", text)

    def test_capture_flags_can_be_disabled_independently(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "lidar_render_enabled: true}",
                "lidar_render_enabled: true, record_color: false, "
                "record_depth: true}"))
        merged, _ = load_collection_config(path)
        self.assertIs(merged["collection"]["record_color"], False)
        self.assertIs(merged["collection"]["record_depth"], True)
        text = "\n".join(emit_shell(merged))
        self.assertIn("export CFG_RECORD_COLOR=False", text)
        self.assertIn("export CFG_RECORD_DEPTH=True", text)

    def test_capture_flags_must_be_booleans(self):
        for value in ('"true"', "1", "null"):
            with self.subTest(value=value):
                path = self.write_config(
                    text=MINIMAL.replace(
                        "lidar_render_enabled: true}",
                        "lidar_render_enabled: true, record_color: %s}"
                        % value))
                with self.assertRaisesRegex(
                        ConfigError, "collection.record_color"):
                    load_collection_config(path)

    def test_both_capture_flags_cannot_be_disabled(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "lidar_render_enabled: true}",
                "lidar_render_enabled: true, record_color: false, "
                "record_depth: false}"))
        with self.assertRaisesRegex(
                ConfigError, "collection_config_capture_disabled"):
            load_collection_config(path)

    def test_depth_cannot_be_disabled(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "lidar_render_enabled: true}",
                "lidar_render_enabled: true, record_color: true, "
                "record_depth: false}"))
        with self.assertRaisesRegex(ConfigError, "record_depth"):
            load_collection_config(path)


    def test_capture_fps_defaults_to_30(self):
        config, _ = load_collection_config(self.write_config())
        text = "\n".join(emit_shell(config))
        self.assertIn("export CFG_CAPTURE_FPS=30", text)

    def test_depth_size_defaults_and_emit(self):
        config, _ = load_collection_config(self.write_config())
        self.assertEqual(config["collection"]["depth_width"], 640)
        self.assertEqual(config["collection"]["depth_height"], 480)
        text = "\n".join(emit_shell(config))
        self.assertIn("export CFG_DEPTH_WIDTH=640", text)
        self.assertIn("export CFG_DEPTH_HEIGHT=480", text)

    def test_gsplat_params_path_is_resolved_and_emitted(self):
        config, _ = load_collection_config(self.write_config())
        self.assertEqual(config["collection"]["gsplat_params"], "")
        text = MINIMAL.replace(
            "collection: {max_scenes: 10, lidar_render_enabled: true}",
            "collection: {max_scenes: 10, lidar_render_enabled: true, "
            "gsplat_params: gsplat_params_flowpilot.yaml}",
        )
        config, _ = load_collection_config(self.write_config(text=text))
        self.assertTrue(
            config["collection"]["gsplat_params"].endswith(
                "gsplat_params_flowpilot.yaml"))
        emitted = "\n".join(emit_shell(config))
        self.assertIn("export CFG_GSPLAT_PARAMS=", emitted)

    def test_depth_size_accepts_flowpilot_resolution(self):
        text = MINIMAL.replace(
            "collection: {max_scenes: 10, lidar_render_enabled: true}",
            "collection: {max_scenes: 10, lidar_render_enabled: true, "
            "depth_width: 160, depth_height: 96}",
        )
        config, _ = load_collection_config(self.write_config(text=text))
        self.assertEqual(config["collection"]["depth_width"], 160)
        self.assertEqual(config["collection"]["depth_height"], 96)
        emitted = "\n".join(emit_shell(config))
        self.assertIn("export CFG_DEPTH_WIDTH=160", emitted)
        self.assertIn("export CFG_DEPTH_HEIGHT=96", emitted)

    def test_rejects_invalid_depth_size(self):
        for key, value in (
                ("depth_width", 0), ("depth_width", -1),
                ("depth_width", 160.0), ("depth_width", True),
                ("depth_height", 0), ("depth_height", -1),
                ("depth_height", 96.0), ("depth_height", True)):
            with self.subTest(key=key, value=value):
                text = MINIMAL.replace(
                    "collection: {max_scenes: 10, lidar_render_enabled: true}",
                    "collection: {max_scenes: 10, lidar_render_enabled: true, "
                    "%s: %r}" % (key, value),
                )
                with self.assertRaisesRegex(ConfigError, key):
                    load_collection_config(self.write_config(text=text))

    def test_rejects_invalid_capture_fps(self):
        text = MINIMAL.replace(
            "collection: {max_scenes: 10, lidar_render_enabled: true}",
            "collection: {max_scenes: 10, lidar_render_enabled: true, "
            "capture_fps: 0}",
        )
        with self.assertRaisesRegex(ConfigError, "capture_fps"):
            load_collection_config(self.write_config(text=text))

    def test_rejects_non_30_capture_fps(self):
        for value in ("15", "60", "true", "30.0"):
            with self.subTest(value=value):
                text = MINIMAL.replace(
                    "collection: {max_scenes: 10, lidar_render_enabled: true}",
                    "collection: {max_scenes: 10, lidar_render_enabled: true, "
                    "capture_fps: %s}" % value,
                )
                with self.assertRaisesRegex(ConfigError, "capture_fps"):
                    load_collection_config(self.write_config(text=text))

    def test_collection_runtime_flags_default_and_emit(self):
        config, _ = load_collection_config(self.write_config())
        for key in ("rviz", "assume_yes", "clean_tmp",
                    "stop_on_error", "dry_run"):
            self.assertIs(config["collection"][key], False)
        self.assertIs(config["collection"]["attach"], True)
        self.assertEqual(config["collection"]["start_at"], "")
        text = "\n".join(emit_shell(config))
        self.assertIn("export CFG_COLLECT_RVIZ=0", text)
        self.assertIn("export CFG_COLLECT_ATTACH=1", text)
        self.assertIn("export CFG_COLLECT_CLEAN_TMP=False", text)
        self.assertIn("export CFG_COLLECT_START_AT=''", text)
        self.assertIn("export CFG_COLLECT_DRY_RUN=False", text)

    def test_collection_rejects_removed_cleanup_keys(self):
        for key in ("cleanup_output", "clean_before"):
            with self.subTest(key=key):
                text = MINIMAL.replace(
                    "collection: {max_scenes: 10, lidar_render_enabled: true}",
                    "collection: {max_scenes: 10, lidar_render_enabled: true, "
                    "%s: true}" % key,
                )
                with self.assertRaisesRegex(ConfigError, "unknown_key"):
                    load_collection_config(self.write_config(text=text))

    def test_collect_mode_defaults_to_scene(self):
        config, _ = load_collection_config(self.write_config())
        self.assertEqual(config["collection"]["mode"], "scene")
        self.assertIs(config["collection"]["batch"], False)
        text = "\n".join(emit_shell(config))
        self.assertIn("export CFG_COLLECT_MODE=scene", text)
        self.assertIn("export CFG_COLLECT_BATCH=False", text)

    def test_invalid_collect_mode_rejected(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "collection: {max_scenes: 10, lidar_render_enabled: true}",
                "collection: {max_scenes: 10, lidar_render_enabled: true, "
                "mode: batch}"))
        with self.assertRaisesRegex(ConfigError, "collection.mode"):
            load_collection_config(path)

    def test_scene_path_overrides_target_scene(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "collection: {max_scenes: 10, lidar_render_enabled: true}",
                "collection: {max_scenes: 10, lidar_render_enabled: true, "
                "scene_path: scene_b}"))
        config, _ = load_collection_config(path)
        self.assertIn("export CFG_TARGET_SCENE_NAME=scene_b",
                      "\n".join(emit_shell(config)))

    def test_absolute_scene_path_derives_scene_name(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "collection: {max_scenes: 10, lidar_render_enabled: true}",
                "collection: {max_scenes: 10, lidar_render_enabled: true, "
                "scene_path: /data/ds/InteriorGS/scene_c}"))
        config, _ = load_collection_config(path)
        self.assertIn("export CFG_TARGET_SCENE_NAME=scene_c",
                      "\n".join(emit_shell(config)))

    def test_scene_path_outside_dataset_rejected(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "collection: {max_scenes: 10, lidar_render_enabled: true}",
                "collection: {max_scenes: 10, lidar_render_enabled: true, "
                "scene_path: /data/other/scene_c}"))
        with self.assertRaisesRegex(ConfigError, "scene_path"):
            load_collection_config(path)

    def test_dataset_path_derives_dataset_scope(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "collection: {max_scenes: 10, lidar_render_enabled: true}",
                "collection: {max_scenes: 10, lidar_render_enabled: true, "
                "dataset_path: /data/ds/OtherGS}"))
        config, _ = load_collection_config(path)
        text = "\n".join(emit_shell(config))
        self.assertIn("export CFG_DATASETS_DIR=/data/ds", text)
        self.assertIn("export CFG_DATASET_NAME=OtherGS", text)

    def test_dataset_path_must_be_absolute(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "collection: {max_scenes: 10, lidar_render_enabled: true}",
                "collection: {max_scenes: 10, lidar_render_enabled: true, "
                "dataset_path: data/ds}"))
        with self.assertRaisesRegex(ConfigError, "dataset_path"):
            load_collection_config(path)

    def test_batch_must_be_boolean(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "collection: {max_scenes: 10, lidar_render_enabled: true}",
                "collection: {max_scenes: 10, lidar_render_enabled: true, "
                "batch: 'true'}"))
        with self.assertRaisesRegex(ConfigError, "batch"):
            load_collection_config(path)

    def test_batch_defaults_and_emit(self):
        config, _ = load_collection_config(self.write_config())
        self.assertEqual(config["batch"], {
            "batch_id": "",
            "concurrency": "auto",
            "gpu": "",
            "timeout": 3600,
            "close_partial": False,
        })
        text = "\n".join(emit_shell(config))
        self.assertIn("export CFG_BATCH_ID=''", text)
        self.assertIn("export CFG_BATCH_CONCURRENCY=auto", text)
        self.assertNotIn("CFG_BATCH_MAX_ATTEMPTS", text)
        self.assertIn("export CFG_BATCH_GPU=''", text)
        self.assertIn("export CFG_BATCH_TIMEOUT=3600", text)
        self.assertIn("export CFG_BATCH_CLOSE_PARTIAL=False", text)

    def test_batch_section_values_and_emit(self):
        text = MINIMAL + (
            "batch: {batch_id: batch_demo, concurrency: 2, "
            "gpu: all, timeout: 1200, close_partial: true}\n")
        config, _ = load_collection_config(self.write_config(text=text))
        self.assertEqual(config["batch"], {
            "batch_id": "batch_demo",
            "concurrency": "2",
            "gpu": "all",
            "timeout": 1200,
            "close_partial": True,
        })
        emitted = "\n".join(emit_shell(config))
        self.assertIn("export CFG_BATCH_ID=batch_demo", emitted)
        self.assertIn("export CFG_BATCH_CONCURRENCY=2", emitted)
        self.assertNotIn("CFG_BATCH_MAX_ATTEMPTS", emitted)
        self.assertIn("export CFG_BATCH_GPU=all", emitted)
        self.assertIn("export CFG_BATCH_TIMEOUT=1200", emitted)
        self.assertIn("export CFG_BATCH_CLOSE_PARTIAL=True", emitted)

    def test_batch_rejects_invalid_values(self):
        cases = (
            ("batch: {concurrency: 0}", "batch.concurrency"),
            ("batch: {concurrency: fast}", "batch.concurrency"),
            ("batch: {concurrency: true}", "batch.concurrency"),
            ("batch: {max_attempts: 2}", "batch.max_attempts"),
            ("batch: {timeout: 0}", "batch.timeout"),
            ("batch: {close_partial: 'true'}", "batch.close_partial"),
            ("batch: {batch_id: 'bad id'}", "batch.batch_id"),
            ("batch: {unknown: 1}", "batch.unknown"),
            ("batch: []", "batch"),
        )
        for extra, message in cases:
            with self.subTest(extra=extra):
                path = self.write_config(text=MINIMAL + extra + "\n")
                with self.assertRaisesRegex(ConfigError, message):
                    load_collection_config(path)

    def test_v_cmd_defaults_to_three(self):
        config, _ = load_collection_config(self.write_config())
        self.assertEqual(config["collection"]["v_cmd_mps"], 3.0)
        self.assertIn("export CFG_V_CMD_MPS=3.0", "\n".join(emit_shell(config)))

    def test_v_cmd_override_is_emitted(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "collection: {max_scenes: 10, lidar_render_enabled: true}",
                "collection: {max_scenes: 10, lidar_render_enabled: true, "
                "v_cmd_mps: 6.5}"))
        config, _ = load_collection_config(path)
        self.assertEqual(config["collection"]["v_cmd_mps"], 6.5)
        self.assertIn("export CFG_V_CMD_MPS=6.5", "\n".join(emit_shell(config)))

    def test_invalid_v_cmd_rejected(self):
        for value in ("0", "-1", ".nan", "fast"):
            path = self.write_config(
                text=MINIMAL.replace(
                    "collection: {max_scenes: 10, lidar_render_enabled: true}",
                    "collection: {max_scenes: 10, lidar_render_enabled: true, "
                    "v_cmd_mps: %s}" % value))
            with self.assertRaisesRegex(
                    ConfigError,
                    "collection_config_(type|range): collection.v_cmd_mps"):
                load_collection_config(path)

    def test_wam_export_section_is_rejected(self):
        path = self.write_config(text=MINIMAL + "wam_export: {enabled: true}\n")
        with self.assertRaisesRegex(ConfigError, "wam_export"):
            load_collection_config(path)

    def test_extends_outside_within_rejected(self):
        within = self.root / "configs"
        within.mkdir()
        outside = self.root / "outside.yaml"
        outside.write_text(textwrap.dedent(MINIMAL), encoding="utf-8")
        child = within / "child.yaml"
        child.write_text("extends: ../outside.yaml\n", encoding="utf-8")
        with self.assertRaisesRegex(
                ConfigError, "collection_config_path_outside"):
            load_collection_config(child, within=within)

    def test_invalid_config_exits_2(self):
        path = self.write_config(text=MINIMAL + "typo: 1\n")
        result = subprocess.run(
            [sys.executable, str(LIB / "read_config.py"), str(path)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("collection_config_unknown_key", result.stderr)


if __name__ == "__main__":
    unittest.main()
