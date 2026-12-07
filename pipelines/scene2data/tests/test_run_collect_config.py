import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


class RunCollectConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.entry = self.root / "pipelines/scene2data/scripts/run_collect.sh"
        self.entry.parent.mkdir(parents=True)
        shutil.copyfile(REPO_ROOT / "pipelines/scene2data/scripts/run_collect.sh", self.entry)
        self.utils = self.root / "pipelines/scene2data/runtime/utils"
        self.utils.mkdir(parents=True)
        (self.utils / "scene.sh").write_text(
            '#!/bin/bash\nprintf "%s\\n" "${COLLECTION_CONFIG:-unset}"\n',
            encoding="utf-8",
        )
        self.configs = self.root / "pipelines/scene2data/configs"
        self.configs.mkdir(parents=True)
        self.example = self.configs / "example.yaml"
        self.example.write_text(
            "extends: base.yaml\n"
            "dataset: {target_scene: scene_a}\n",
            encoding="utf-8",
        )
        (self.configs / "base.yaml").write_text(
            "profile: zero-foundry-collection\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def run_entry(self, *args):
        return subprocess.run(
            ["bash", str(self.entry), *args],
            capture_output=True, text=True,
        )

    def test_config_flag_is_exported_to_mode(self):
        result = self.run_entry("--config", str(self.example), "scene")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), str(self.example))

    def test_config_outside_configs_dir_rejected(self):
        outside = self.root / "outside.yaml"
        outside.write_text("profile: zero-foundry-collection\n")
        result = self.run_entry("--config", str(outside), "scene")
        self.assertEqual(result.returncode, 2)
        self.assertIn("configs", result.stderr)

    def test_no_config_flag_leaves_selector_unset(self):
        result = self.run_entry("--scene", "x")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "unset")

    def test_dataset_mode_dispatches_to_all_script(self):
        (self.utils / "all.sh").write_text(
            '#!/bin/bash\nprintf "dataset-mode\\n"\n', encoding="utf-8")
        result = self.run_entry("dataset")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "dataset-mode")

    def test_batch_and_manager_modes_are_not_dispatched(self):
        for mode in ("batch", "manager"):
            with self.subTest(mode=mode):
                result = self.run_entry(mode)
                self.assertEqual(result.returncode, 2)
                self.assertIn("未知模式", result.stderr)


if __name__ == "__main__":
    unittest.main()
