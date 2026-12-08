import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_SH = REPO_ROOT / "pipelines/scene2data/config.sh"
CONFIGS = REPO_ROOT / "pipelines/scene2data/configs"


def run_config(config_path, env=None):
    script = textwrap.dedent(f"""
        set -euo pipefail
        source "{CONFIG_SH}"
        printf '%s\\n' "$CONTAINER_NAME" "$DATASETS_DIR" "$DATASET_NAME" \\
          "$TARGET_TYPE" "$LIDAR_RENDER_ENABLED" "$TASK_GROUPS_NUM" \\
          "$DATA_OUTPUT_DIR" "$REPO_ROOT" "$COLLECTION_ROOT" "$SCRIPTS_ROOT" "$TOOLS_ROOT" \\
          "$TARGET_SCENE_NAME" "$VISUALIZATION_MODE" "$LIDAR_RENDER_ENABLED" \\
          "${{TARGETS_NUM-unset}}" "$CONTAINER_IMAGE" "$CONTAINER_RENDERER_IMAGE" \\
          "$RENDERER_NETWORK" "$RENDERER_SERVICE_URL" \\
          "$RECORD_COLOR" "$RECORD_DEPTH" "$CAPTURE_FPS" \\
          "$DEPTH_WIDTH" "$DEPTH_HEIGHT"
    """)
    full_env = os.environ.copy()
    full_env["COLLECTION_CONFIG"] = str(config_path)
    if env:
        full_env.update(env)
    return subprocess.run(["bash", "-c", script], env=full_env, capture_output=True, text=True)


class ConfigShTests(unittest.TestCase):
    def test_config_sh_exports_yaml_values(self):
        result = run_config(CONFIGS / "base.yaml")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], "zero-foundry")
        self.assertEqual(lines[1], "/media/wzq/dr132/Datasets")
        self.assertEqual(lines[2], "InteriorGS")
        self.assertEqual(lines[3], "point")
        self.assertEqual(lines[4], "True")
        self.assertEqual(lines[5], "10")
        self.assertEqual(lines[6], str(REPO_ROOT / "pipelines/scene2data/data"))
        self.assertEqual(lines[15], "zero-foundry:scene2data")
        self.assertEqual(lines[16], "robokit:latest")
        self.assertEqual(lines[19], "False")
        self.assertEqual(lines[20], "True")
        self.assertEqual(lines[21], "30")
        self.assertEqual(lines[22], "640")
        self.assertEqual(lines[23], "480")

    def test_config_sh_ignores_environment_overrides(self):
        result = run_config(
            CONFIGS / "base.yaml",
            {"DATASETS_DIR": "/tmp/ignored", "DATASET_NAME": "Ignored"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("/media/wzq/dr132/Datasets", result.stdout)
        self.assertNotIn("/tmp/ignored", result.stdout)
        self.assertNotIn("Ignored", result.stdout)

    def test_config_sh_uses_example_config(self):
        result = run_config(CONFIGS / "example.yaml")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[2], "InteriorGS")
        self.assertEqual(lines[5], "2")

    def test_config_sh_rejects_unknown_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text((CONFIGS / "base.yaml").read_text() + "\ntypo: 1\n")
            result = run_config(bad)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("collection_config_unknown_key", result.stderr)

    def test_config_sh_applies_runtime_overrides(self):
        result = run_config(
            CONFIGS / "base.yaml",
            {
                "TARGET_SCENE_NAME": "scene_runtime",
                "VISUALIZATION_MODE": "off",
                "LIDAR_RENDER_ENABLED": "False",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[11], "scene_runtime")
        self.assertEqual(lines[12], "off")
        self.assertEqual(lines[13], "False")

    def test_config_sh_applies_capture_overrides(self):
        result = run_config(
            CONFIGS / "base.yaml",
            {
                "RECORD_COLOR": "False",
                "RECORD_DEPTH": "True",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[19], "False")
        self.assertEqual(lines[20], "True")

    def test_config_sh_rejects_depth_override(self):
        result = run_config(CONFIGS / "base.yaml", {"RECORD_DEPTH": "False"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RECORD_DEPTH", result.stderr)

    def test_repository_configs_load(self):
        for name in ("base.yaml", "zerowam.yaml", "zerowam_test.yaml",
                     "example.yaml"):
            with self.subTest(name=name):
                result = run_config(CONFIGS / name)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_config_sh_fatal_error_does_not_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text((CONFIGS / "base.yaml").read_text() + "\ntypo: 1\n")
            script = textwrap.dedent(f"""
                source "{CONFIG_SH}"
                echo AFTER
            """)
            env = os.environ.copy()
            env["COLLECTION_CONFIG"] = str(bad)
            result = subprocess.run(
                ["bash", "-c", script], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("AFTER", result.stdout)

    def test_config_sh_provides_derived_roots(self):
        result = run_config(CONFIGS / "base.yaml")
        lines = result.stdout.splitlines()
        self.assertEqual(lines[7], str(REPO_ROOT))
        self.assertEqual(lines[8], str(REPO_ROOT / "pipelines/scene2data"))
        self.assertEqual(lines[9], str(REPO_ROOT / "pipelines/scene2data/scripts"))
        self.assertEqual(lines[10], str(REPO_ROOT / "pipelines/scene2data/tools"))

    def test_config_sh_exposes_renderer_defaults(self):
        result = run_config(CONFIGS / "base.yaml")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[17], "zero-foundry-render")
        self.assertEqual(
            lines[18], "http://zero-foundry-robokit-service:8080")

    def test_config_sh_applies_renderer_env_overrides(self):
        result = run_config(
            CONFIGS / "base.yaml",
            {
                "RENDERER_SERVICE_PORT": "9090",
                "RENDERER_SERVICE_CONTAINER": "renderer-test",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[17], "zero-foundry-render")
        self.assertEqual(
            lines[18], "http://renderer-test:9090")


if __name__ == "__main__":
    unittest.main()
