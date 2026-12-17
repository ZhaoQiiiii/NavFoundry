import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "pipelines/scene2data/scripts"
RUNTIME_UTILS = REPO_ROOT / "pipelines/scene2data/runtime/utils"


class CollectConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        collection = self.root / "pipelines/scene2data"
        scripts = collection / "scripts"
        utils = collection / "runtime/utils"
        configs = collection / "configs"
        for path in (scripts, utils, configs):
            path.mkdir(parents=True)

        shutil.copyfile(SCRIPTS / "collect.sh", scripts / "collect.sh")
        shutil.copyfile(RUNTIME_UTILS / "entry_config.sh",
                        utils / "entry_config.sh")
        shutil.copyfile(
            REPO_ROOT / "pipelines/scene2data/config.sh",
            collection / "config.sh")
        for name in ("config_loader.py", "collection_config.py",
                     "read_config.py"):
            shutil.copyfile(RUNTIME_UTILS / name, utils / name)
        for name in ("scene_entry.sh", "dataset_entry.sh"):
            (utils / name).write_text(
                "#!/bin/bash\n"
                'printf "%s %s %s\\n" "${COLLECT_MODE:-unset}" '
                '"${TARGET_SCENE_NAME:-unset}" '
                '"${COLLECTION_CONFIG:-unset}"\n',
                encoding="utf-8",
            )
        (utils / "batch.sh").write_text(
            "#!/bin/bash\n"
            'printf "%s %s\\n" "batch" "${COLLECTION_CONFIG:-unset}"\n',
            encoding="utf-8",
        )
        self.entry = scripts / "collect.sh"
        self.base = configs / "base.yaml"
        self.write_config("scene")

    def tearDown(self):
        self.tmp.cleanup()

    def write_config(self, mode):
        (self.base).write_text(
            "profile: zero-foundry-collection\n"
            "container: {name: zero-foundry, visualization_mode: \"off\", "
            "image: zero-foundry:scene2data, renderer_image: robokit:latest}\n"
            "paths: {datasets_dir: \"%s\", data_output_dir: \"\"}\n"
            "dataset: {name: InteriorGS, target_scene: \"\", "
            "target_type: point}\n"
            "preprocess:\n"
            "  denoise: {max_size: 3.0, min_opacity: 0.1, "
            "sor_neighbors: 20, sor_std_ratio: 2.0}\n"
            "collection:\n"
            "  mode: %s\n"
            "  scene_path: scene_a\n"
            "  dataset_path: \"%s\"\n"
            "  batch: false\n"
            "  max_scenes: 10\n"
            "  lidar_render_enabled: true\n"
            "task: {groups: 1, targets: 1}\n"
            % (self.root / "datasets", mode, self.root / "datasets/InteriorGS"),
            encoding="utf-8",
        )

    def run_entry(self, *args):
        return subprocess.run(
            ["bash", str(self.entry), *args],
            capture_output=True, text=True,
        )

    def test_scene_mode_dispatches_scene_entry(self):
        result = self.run_entry("--config", str(self.base))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.split(),
            ["scene", "scene_a", str(self.base)],
        )

    def test_dataset_mode_dispatches_dataset_entry(self):
        self.write_config("dataset")
        result = self.run_entry("--config", str(self.base))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.split(),
            ["dataset", "scene_a", str(self.base)],
        )

    def test_batch_flag_dispatches_batch_entry(self):
        result = self.run_entry("--batch", "--config", str(self.base))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.split(),
            ["batch", str(self.base)],
        )

    def test_config_outside_configs_dir_rejected(self):
        outside = self.root / "outside.yaml"
        outside.write_text(self.base.read_text(encoding="utf-8"),
                           encoding="utf-8")
        result = self.run_entry("--config", str(outside))
        self.assertEqual(result.returncode, 2)
        self.assertIn("configs", result.stderr)

    def test_invalid_mode_rejected(self):
        self.write_config("batch")
        result = self.run_entry("--config", str(self.base))
        self.assertEqual(result.returncode, 2)
        self.assertIn("collection.mode", result.stderr)

    def test_extra_cli_argument_rejected(self):
        result = self.run_entry("--config", str(self.base), "--scene", "x")
        self.assertEqual(result.returncode, 2)
        self.assertIn("只接受 --config", result.stderr)

    def test_help_does_not_load_config(self):
        result = self.run_entry("--config", "missing.yaml", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("collect.sh", result.stdout)


if __name__ == "__main__":
    unittest.main()
