"""多地图对比脚本的隔离副本、计划摘要与导航记录传递。"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPARE = REPO_ROOT / "pipelines/scene2data/runtime/utils/compare_map_sources.sh"
RUN_ATTEMPT = REPO_ROOT / "pipelines/scene2data/runtime/utils/run_attempt.sh"
CONFIGS = REPO_ROOT / "pipelines/scene2data/configs"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_scene(scene_dir):
    output = scene_dir / "output"
    output.mkdir(parents=True)
    (output / "3dgs.ply").write_bytes(b"ply\n")
    (output / "3dgs.collision.glb").write_bytes(b"glb")
    (output / "3dgs.pcd").write_bytes(b"old-center-pcd")
    (output / "mesh_surface.pcd").write_bytes(b"old-real-mesh-pcd")


def write_plan(plan_dir):
    plan_dir.mkdir(parents=True)
    (plan_dir / "all_tasks.txt").write_text(
        "Group 1\n0 0 0 0 0 0 0\n1 0 0 0 0 0 0\n", encoding="utf-8"
    )
    (plan_dir / "prompts.txt").write_text("Group 1\n找椅子\n", encoding="utf-8")
    (plan_dir / "offset.txt").write_text("0.1 0.2 0.0\n", encoding="utf-8")
    payload = {
        "schema": "zero-foundry/scene-plan-v1",
        "scene_key": "real",
        "scene_name": "scene_a",
        "dataset_name": "InteriorGS",
        "target_type": "point",
        "yaw_mode": "LOOK_TARGET",
        "discrete": True,
        "targets_num": 1,
        "groups_requested": 1,
        "groups": [{"group_id": "1", "targets_in_group": 1, "expected_samples": 1}],
    }
    (plan_dir / "plan.json").write_text(json.dumps(payload), encoding="utf-8")


def write_fake_docker(stub_bin):
    marker = stub_bin / "container_exists"
    script = stub_bin / "docker"
    script.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = "image" ]; then exit 0; fi\n'
        'if [ "$1" = "ps" ]; then [ -f "' + str(marker) + '" ] && echo fake-container; exit 0; fi\n'
        'if [ "$1" = "run" ]; then\n'
        '  case "$*" in *--name\\ zero-foundry-robokit-service*) exit 0 ;; esac\n'
        '  touch "' + str(marker) + '"; exit 0\n'
        'fi\n'
        'if [ "$1" = "inspect" ]; then\n'
        '  case "$*" in\n'
        '    *State.Running*) echo false ;;\n'
        '    *State.ExitCode*) echo 20 ;;\n'
        '    *) echo "" ;;\n'
        "  esac\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.scene = self.root / "datasets/InteriorGS/scene_a"
        write_scene(self.scene)
        self.plan = self.root / "plan"
        write_plan(self.plan)
        self.candidates = self.root / "candidates"
        self.candidates.mkdir()
        (self.candidates / "gaussian.pcd").write_bytes(b"gaussian-pcd")
        (self.candidates / "faces.pcd").write_bytes(b"faces-pcd")
        (self.candidates / "mesh_surface.pcd").write_bytes(b"final-pcd")
        self.workspace = self.root / "workspace"
        self.output = self.root / "output"

    def tearDown(self):
        self.tmp.cleanup()

    def run_prepare(self, candidates=None):
        candidates = candidates or [
            self.candidates / "gaussian.pcd",
            self.candidates / "faces.pcd",
            self.candidates / "mesh_surface.pcd",
        ]
        command = [
            "bash",
            str(COMPARE),
            "--scene-dir", str(self.scene),
            "--plan-dir", str(self.plan),
            "--workspace-dir", str(self.workspace),
            "--output-dir", str(self.output),
            "--repeats", "1",
            "--prepare-only",
        ]
        for candidate in candidates:
            command.extend(["--candidate-pcd", str(candidate)])
        return subprocess.run(command, capture_output=True, text=True)

    def test_candidate_scene_uses_fixed_path_and_original_is_unchanged(self):
        originals = {
            path.relative_to(self.scene): sha256(path)
            for path in self.scene.rglob("*")
            if path.is_file()
        }
        result = self.run_prepare()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        after = {
            path.relative_to(self.scene): sha256(path)
            for path in self.scene.rglob("*")
            if path.is_file()
        }
        self.assertEqual(originals, after)

        expected = {
            "gaussian": b"gaussian-pcd",
            "faces": b"faces-pcd",
            "final": b"final-pcd",
        }
        for name, content in expected.items():
            scene_out = self.workspace / name / "InteriorGS" / "scene_a"
            pcd = scene_out / "output" / "mesh_surface.pcd"
            self.assertTrue(pcd.is_file())
            self.assertEqual(pcd.read_bytes(), content)
            self.assertFalse((scene_out / "output" / "3dgs.pcd").exists())
            self.assertEqual(
                (scene_out / "output" / "3dgs.collision.glb").read_bytes(), b"glb"
            )
            self.assertEqual((scene_out / "output" / "3dgs.ply").read_bytes(), b"ply\n")

    def test_plans_share_tasks_but_record_candidate_pcd_digest(self):
        result = self.run_prepare()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        plans = {}
        for name in ("gaussian", "faces", "final"):
            plan = json.loads((self.workspace / name / "plan" / "plan.json").read_text())
            plans[name] = plan
            scene_out = self.workspace / name / "InteriorGS" / "scene_a"
            pcd = scene_out / "output" / "mesh_surface.pcd"
            self.assertEqual(plan["inputs"]["output/mesh_surface.pcd"]["sha256"], sha256(pcd))
            glb = scene_out / "output" / "3dgs.collision.glb"
            self.assertEqual(plan["inputs"]["output/3dgs.collision.glb"]["sha256"], sha256(glb))
            self.assertEqual(plan["scene_name"], "scene_a")
        self.assertEqual(len({plan["plan_sha256"] for plan in plans.values()}), 1)
        for name in plans:
            frozen = self.output / name / "plan.json"
            self.assertTrue(frozen.is_file())
            self.assertEqual(json.loads(frozen.read_text())["scene_key"], name)

        manifest = json.loads((self.output / "experiment.json").read_text())
        self.assertEqual(set(manifest["candidates"]), {"gaussian", "faces", "final"})
        for name in manifest["candidates"]:
            self.assertEqual(
                manifest["candidates"][name]["pcd_sha256"],
                sha256(self.workspace / name / "InteriorGS" / "scene_a" / "output" / "mesh_surface.pcd"),
            )

    def test_missing_candidate_is_not_silently_replaced(self):
        result = self.run_prepare(
            [self.candidates / "gaussian.pcd", self.root / "missing.pcd", self.candidates / "mesh_surface.pcd"]
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.workspace / "missing").exists())

    def test_duplicate_candidate_names_are_rejected(self):
        duplicate_dir = self.root / "duplicate"
        duplicate_dir.mkdir()
        (duplicate_dir / "mesh_surface.pcd").write_bytes(b"another-final")
        result = self.run_prepare(
            [self.candidates / "mesh_surface.pcd", duplicate_dir / "mesh_surface.pcd"]
        )
        self.assertNotEqual(result.returncode, 0)


    def test_trailing_slash_scene_dir_is_normalized(self):
        command = [
            "bash",
            str(COMPARE),
            "--scene-dir", str(self.scene) + "/",
            "--plan-dir", str(self.plan),
            "--workspace-dir", str(self.workspace),
            "--output-dir", str(self.output),
            "--repeats", "1",
            "--prepare-only",
            "--candidate-pcd", str(self.candidates / "gaussian.pcd"),
            "--candidate-pcd", str(self.candidates / "mesh_surface.pcd"),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        manifest = json.loads((self.output / "experiment.json").read_text())
        self.assertEqual(set(manifest["candidates"]), {"gaussian", "final"})

    def test_unsafe_candidate_names_are_rejected(self):
        for filename in (".pcd", "..pcd"):
            candidate = self.candidates / filename
            candidate.write_bytes(b"unsafe")
            result = self.run_prepare([self.candidates / "gaussian.pcd", candidate])
            self.assertNotEqual(result.returncode, 0, filename)

class NavigationEvalPropagationTests(unittest.TestCase):
    def test_prepare_does_not_forward_map_options_to_attempt(self):
        text = COMPARE.read_text(encoding="utf-8")
        self.assertIn("--candidate-pcd", text)
        self.assertIn("--nav-eval", text)
        self.assertIn('--target-type "$TARGET_TYPE"', text)
        self.assertIn('--yaw-mode "$YAW_MODE"', text)
        for token in ('--groups "$GROUPS_REQUESTED"', '--targets "$TARGETS"'):
            self.assertIn(token, text, token)
        attempt_text = RUN_ATTEMPT.read_text(encoding="utf-8")
        for token in ("--candidate-pcd", "--map-pcd", "--map-source"):
            self.assertNotIn(token, attempt_text)

    def test_evaluation_failure_is_not_reported_as_success(self):
        text = COMPARE.read_text(encoding="utf-8")
        eval_index = text.rindex("evaluate_runs.py")
        tail = text[eval_index:]
        self.assertIn("|| die", tail)
        self.assertIn("summary.json", tail)

    def test_group_results_are_copied_for_archive_stats(self):
        text = COMPARE.read_text(encoding="utf-8")
        self.assertIn('$OUTPUT_DIR/$candidate_name/group_results', text)

    def test_run_attempt_nav_eval_writes_container_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "datasets/InteriorGS/scene_a"
            write_scene(scene)
            plan = root / "plan"
            write_plan(plan)
            batch = root / "batch"
            batch.mkdir()
            stub_bin = root / "bin"
            stub_bin.mkdir()
            write_fake_docker(stub_bin)
            env = os.environ.copy()
            env["PATH"] = f"{stub_bin}:{env['PATH']}"
            result = subprocess.run(
                [
                    "bash", str(RUN_ATTEMPT),
                    "--batch-dir", str(batch),
                    "--batch-id", "test",
                    "--attempt-id", "r1",
                    "--scene-key", "final",
                    "--scene-dir", str(scene),
                    "--datasets-dir", str(root / "datasets"),
                    "--collect-only",
                    "--plan-dir", str(plan),
                    "--nav-eval",
                    "--timeout", "5",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            attempt_dir = batch / "attempts" / "final" / "r1"
            attempt_env = (attempt_dir / "attempt.env").read_text()
            self.assertIn("ZW_NAV_EVAL_DIR=/workspace/attempt/navigation_eval", attempt_env)
            self.assertIn(
                "COLLECTION_CONFIG=/workspace/ZeroFoundry/pipelines/scene2data/configs/base.yaml",
                attempt_env,
            )
            self.assertIn("ZW_LIDAR_RENDER_ENABLED=", attempt_env)
            self.assertIn("ZW_VISUALIZATION_MODE=off", attempt_env)
            self.assertTrue((attempt_dir / "navigation_eval").is_dir())
            # 容器由 stub 立即退出；关键是环境与目录在启动前已落盘
            self.assertIn("attempt_status.json", " ".join(p.name for p in attempt_dir.iterdir()))

    def test_compare_passes_isolated_datasets_dir(self):
        text = COMPARE.read_text(encoding="utf-8")
        self.assertIn('--datasets-dir "$WORKSPACE_DIR"', text)
        self.assertNotIn("env DATASETS_DIR=", text)

    def test_run_attempt_translates_nested_config_for_container(self):
        with tempfile.TemporaryDirectory(dir=CONFIGS) as config_dir:
            nested = Path(config_dir) / "nested.yaml"
            nested.write_text(
                (CONFIGS / "base.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scene = root / "datasets/InteriorGS/scene_a"
                write_scene(scene)
                plan = root / "plan"
                write_plan(plan)
                batch = root / "batch"
                batch.mkdir()
                stub_bin = root / "bin"
                stub_bin.mkdir()
                write_fake_docker(stub_bin)
                env = os.environ.copy()
                env["PATH"] = f"{stub_bin}:{env['PATH']}"
                env["COLLECTION_CONFIG"] = str(nested)
                subprocess.run(
                    [
                        "bash", str(RUN_ATTEMPT),
                        "--batch-dir", str(batch),
                        "--batch-id", "test",
                        "--attempt-id", "r1",
                        "--scene-key", "final",
                        "--scene-dir", str(scene),
                        "--datasets-dir", str(root / "datasets"),
                        "--collect-only",
                        "--plan-dir", str(plan),
                        "--timeout", "5",
                    ],
                    env=env, capture_output=True, text=True,
                )
                attempt_env = (
                    batch / "attempts" / "final" / "r1" / "attempt.env"
                ).read_text(encoding="utf-8")
                expected = (
                    "/workspace/ZeroFoundry/pipelines/scene2data/configs/"
                    "%s/nested.yaml" % Path(config_dir).name
                )
                self.assertIn("COLLECTION_CONFIG=%s" % expected, attempt_env)

    def test_run_attempt_rejects_config_outside_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside.yaml"
            outside.write_text(
                (REPO_ROOT / "pipelines/scene2data/configs/base.yaml").read_text(
                    encoding="utf-8"),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["COLLECTION_CONFIG"] = str(outside)
            result = subprocess.run(
                ["bash", str(RUN_ATTEMPT), "--batch-dir", str(root)],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("configs", result.stderr)


if __name__ == "__main__":
    unittest.main()
