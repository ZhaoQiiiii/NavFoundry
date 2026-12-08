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
                "record_depth: true}") + "wam_export: {enabled: false}\n")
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
                "record_depth: false}") + "wam_export: {enabled: false}\n")
        with self.assertRaisesRegex(
                ConfigError, "collection_config_capture_disabled"):
            load_collection_config(path)

    def test_wam_export_allows_depth_only(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "lidar_render_enabled: true}",
                "lidar_render_enabled: true, record_color: false, "
                "record_depth: true}"))
        merged, _ = load_collection_config(path)
        self.assertIs(merged["collection"]["record_color"], False)
        self.assertIs(merged["collection"]["record_depth"], True)

    def test_wam_export_requires_depth(self):
        path = self.write_config(
            text=MINIMAL.replace(
                "lidar_render_enabled: true}",
                "lidar_render_enabled: true, record_color: true, "
                "record_depth: false}"))
        with self.assertRaisesRegex(
                ConfigError, "collection_config_wam_depth_required"):
            load_collection_config(path)


    def test_capture_fps_defaults_to_30(self):
        config, _ = load_collection_config(self.write_config())
        text = "\n".join(emit_shell(config))
        self.assertIn("export CFG_CAPTURE_FPS=30", text)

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
        for key in ("rviz", "assume_yes", "cleanup_output", "clean_before",
                    "stop_on_error", "dry_run"):
            self.assertIs(config["collection"][key], False)
        self.assertIs(config["collection"]["attach"], True)
        self.assertEqual(config["collection"]["start_at"], "")
        text = "\n".join(emit_shell(config))
        self.assertIn("export CFG_COLLECT_RVIZ=0", text)
        self.assertIn("export CFG_COLLECT_ATTACH=1", text)
        self.assertIn("export CFG_COLLECT_CLEANUP_OUTPUT=False", text)
        self.assertIn("export CFG_COLLECT_START_AT=''", text)
        self.assertIn("export CFG_COLLECT_DRY_RUN=False", text)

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

    def test_clean_raw_after_export_defaults_to_false(self):
        config, _ = load_collection_config(self.write_config())
        self.assertIs(config["wam_export"]["clean_raw_after_export"], False)
        self.assertIn(
            "export CFG_WAM_CLEAN_RAW_AFTER_EXPORT=False",
            "\n".join(emit_shell(config)))

    def test_clean_raw_after_export_can_be_enabled(self):
        path = self.write_config(
            text=MINIMAL + "wam_export: {clean_raw_after_export: true}\n")
        config, _ = load_collection_config(path)
        self.assertIs(config["wam_export"]["clean_raw_after_export"], True)
        self.assertIn(
            "export CFG_WAM_CLEAN_RAW_AFTER_EXPORT=True",
            "\n".join(emit_shell(config)))

    def test_clean_raw_after_export_rejects_non_boolean(self):
        path = self.write_config(
            text=MINIMAL
            + "wam_export: {clean_raw_after_export: 'true'}\n")
        with self.assertRaisesRegex(ConfigError, "clean_raw_after_export"):
            load_collection_config(path)

    def test_camera_pitch_is_optional_and_emitted(self):
        config, _ = load_collection_config(self.write_config())
        self.assertIsNone(config["wam_export"]["camera_pitch_deg"])
        self.assertIn(
            "export CFG_WAM_CAMERA_PITCH_DEG=''", "\n".join(emit_shell(config)))
        path = self.write_config(
            text=MINIMAL + "wam_export: {camera_pitch_deg: -15.0}\n")
        config, _ = load_collection_config(path)
        self.assertEqual(config["wam_export"]["camera_pitch_deg"], -15.0)
        self.assertIn(
            "export CFG_WAM_CAMERA_PITCH_DEG=-15.0", "\n".join(emit_shell(config)))

    def test_camera_pitch_rejects_bool_and_nan(self):
        for value in ("true", ".nan", "fast"):
            with self.subTest(value=value):
                path = self.write_config(
                    text=MINIMAL
                    + "wam_export: {camera_pitch_deg: %s}\n" % value)
                with self.assertRaisesRegex(
                        ConfigError, "camera_pitch_deg"):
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
