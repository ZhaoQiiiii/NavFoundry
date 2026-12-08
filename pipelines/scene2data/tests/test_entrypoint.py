"""采集公开入口应能从任意目录定位仓库根。"""

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
COLLECT_ENTRYPOINT = (
    REPO_ROOT / "pipelines" / "scene2data" / "scripts" / "collect.sh")
BUILD_ENTRYPOINT = REPO_ROOT / "pipelines" / "scene2data" / "scripts" / "build.sh"
SETUP_ENTRYPOINT = REPO_ROOT / "pipelines" / "scene2data" / "scripts" / "setup.sh"
OLD_VENV_SCRIPT = REPO_ROOT / "pipelines" / "scene2data" / "runtime" / "utils" / "setup_venv.sh"


class EntrypointTests(unittest.TestCase):
    def test_help_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                ["bash", str(COLLECT_ENTRYPOINT), "--help"],
                cwd=tmp,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("collect.sh", result.stdout)
        self.assertIn("collection.mode", result.stdout)


class BuildEntrypointTests(unittest.TestCase):
    def test_help_reaches_build_script_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                ["bash", str(BUILD_ENTRYPOINT), "--help"],
                cwd=tmp,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("build.sh", result.stderr)


class SetupEntrypointTests(unittest.TestCase):
    def test_provisions_host_venv_after_image_builds(self):
        text = SETUP_ENTRYPOINT.read_text(encoding="utf-8")
        self.assertIn('$COLLECTION_ROOT/.venv', text)
        self.assertIn("uv venv", text)
        self.assertIn("uv pip install", text)
        self.assertLess(
            text.index('for target in "${TARGETS[@]}"'),
            text.rindex("setup_host_venv"),
        )

    def test_legacy_setup_venv_script_is_removed(self):
        self.assertFalse(OLD_VENV_SCRIPT.exists())


if __name__ == "__main__":
    unittest.main()
