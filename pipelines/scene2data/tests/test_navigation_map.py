"""正式采集入口只读取固定 mesh_surface.pcd 的契约测试。"""

import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "pipelines/scene2data/scripts"
RUNTIME = REPO_ROOT / "pipelines/scene2data/runtime"
SCENE_PLAN = REPO_ROOT / "pipelines/scene2data/tools/batch_collection/scene_plan.py"
PRODUCTION_NAV_FILES = (
    RUNTIME / "utils/scene_entry.sh",
    RUNTIME / "utils/run_super.sh",
    RUNTIME / "utils/batch_scene_entry.sh",
    SCENE_PLAN,
)


def load_scene_plan_module():
    spec = importlib.util.spec_from_file_location("scene_plan_under_test", SCENE_PLAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_required_scene(scene_dir, *, old_pcd=False, mesh_pcd=False, glb=True):
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "3dgs.ply").write_bytes(b"ply\n")
    output = scene_dir / "output"
    output.mkdir(parents=True, exist_ok=True)
    (output / "3dgs.ply").symlink_to("../3dgs.ply")
    if glb:
        (output / "3dgs.collision.glb").write_bytes(b"glb")
    if old_pcd:
        (output / "3dgs.pcd").write_bytes(b"old-pcd")
    if mesh_pcd:
        (output / "mesh_surface.pcd").write_bytes(b"mesh-pcd")


def write_sandbox_scripts(root, container_exit=1, collect_exit=0):
    """复制公开入口、scene/config，并把 preprocess、container 换成可观测 stub。"""
    public = root / "pipelines" / "scene2data" / "scripts"
    collection = root / "pipelines/scene2data"
    utils = collection / "runtime/utils"
    configs = collection / "configs"
    public.mkdir(parents=True)
    utils.mkdir(parents=True)
    configs.mkdir(parents=True)
    for name in ("config_loader.py", "collection_config.py", "read_config.py"):
        shutil.copyfile(RUNTIME / "utils" / name, utils / name)
    base_config = (REPO_ROOT / "pipelines/scene2data/configs/base.yaml").read_text(
        encoding="utf-8")
    base_config = base_config.replace(
        "datasets_dir: /media/wzq/dr132/Datasets",
        "datasets_dir: %s" % (root / "datasets"),
    )
    base_config = re.sub(
        r"^  scene_path:.*$", "  scene_path: scene_a",
        base_config, count=1, flags=re.M)
    base_config = re.sub(
        r"^  dataset_path:.*\n", "", base_config, count=1, flags=re.M)
    (configs / "base.yaml").write_text(base_config, encoding="utf-8")
    shutil.copyfile(
        REPO_ROOT / "pipelines/scene2data/scripts/collect.sh",
        public / "collect.sh")
    shutil.copyfile(
        REPO_ROOT / "pipelines/scene2data/runtime/utils/entry_config.sh",
        utils / "entry_config.sh")
    shutil.copyfile(REPO_ROOT / "pipelines/scene2data/config.sh", collection / "config.sh")
    shutil.copyfile(RUNTIME / "utils/scene_entry.sh", utils / "scene_entry.sh")
    (utils / "preprocess.sh").write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$*" >> "' + str(root / "preprocess.log") + '"\n'
        "exit 0\n"
    )
    (utils / "container.sh").write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$*" >> "' + str(root / "container.log") + '"\n'
        f"exit {container_exit}\n"
    )
    (utils / "renderer_service.sh").write_text("#!/bin/bash\nexit 0\n")
    bin_dir = root / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(
        "#!/bin/bash\n"
        f'case "$*" in *session.sh\\ start*) exit {collect_exit} ;; esac\n'
        "exit 0\n"
    )
    for path in (utils / "preprocess.sh", utils / "container.sh",
                 utils / "renderer_service.sh", bin_dir / "docker"):
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return public / "collect.sh"


class RunCollectReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.script = write_sandbox_scripts(self.root)
        self.datasets = self.root / "datasets"
        self.scene = self.datasets / "InteriorGS" / "scene_a"
        self.scene.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def run_collect(self):
        return subprocess.run(
            ["bash", str(self.script)],
            capture_output=True,
            text=True,
        )

    def test_old_pcd_alone_does_not_satisfy_readiness(self):
        write_required_scene(self.scene, old_pcd=True)
        result = self.run_collect()
        self.assertEqual(result.returncode, 20, result.stdout + result.stderr)
        self.assertTrue((self.root / "preprocess.log").exists())
        self.assertFalse((self.root / "container.log").exists())

    def test_formal_inputs_satisfy_readiness(self):
        write_required_scene(self.scene, mesh_pcd=True)
        result = self.run_collect()
        # readiness 通过后才会创建容器；stub 容器失败返回 21
        self.assertEqual(result.returncode, 21, result.stdout + result.stderr)
        self.assertFalse((self.root / "preprocess.log").exists())
        self.assertTrue((self.root / "container.log").exists())
        container_log = (self.root / "container.log").read_text(encoding="utf-8")
        self.assertIn("--visualization-mode off", container_log)
        self.assertIn("--datasets-dir %s" % self.datasets, container_log)
        self.assertIn("--image zero-foundry:scene2data ", container_log)

    def test_missing_glb_triggers_preprocess_even_when_pcd_exists(self):
        write_required_scene(self.scene, mesh_pcd=True, glb=False)
        result = self.run_collect()
        self.assertEqual(result.returncode, 20, result.stdout + result.stderr)
        self.assertTrue((self.root / "preprocess.log").exists())
        self.assertFalse((self.root / "container.log").exists())

    def test_empty_mesh_surface_pcd_does_not_satisfy_readiness(self):
        write_required_scene(self.scene, mesh_pcd=True)
        (self.scene / "output" / "mesh_surface.pcd").write_bytes(b"")
        result = self.run_collect()
        self.assertEqual(result.returncode, 20, result.stdout + result.stderr)
        self.assertTrue((self.root / "preprocess.log").exists())
        self.assertFalse((self.root / "container.log").exists())

    def test_scene_rejects_config_outside_configs(self):
        outside = self.root / "outside.yaml"
        outside.write_text(
            (self.root / "pipelines/scene2data/configs/base.yaml").read_text(
                encoding="utf-8"),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["COLLECTION_CONFIG"] = str(outside)
        result = subprocess.run(
            ["bash", str(self.root / "pipelines/scene2data/runtime/utils/scene_entry.sh"),
             "--scene", "scene_a", "--yes", "--no-attach"],
            env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("configs", result.stderr)


class NavigationPathContractTests(unittest.TestCase):
    def test_production_files_name_only_the_fixed_map(self):
        for path in PRODUCTION_NAV_FILES:
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".sh":
                self.assertNotIn("3dgs.pcd", text, f"{path} still references 3dgs.pcd")
            self.assertIn("mesh_surface.pcd", text, f"{path} does not reference mesh_surface.pcd")

    def test_no_map_selection_interface_exists(self):
        forbidden = ("--map-pcd", "--map-source", "MAP_PCD", "MAP_SOURCE", "MAP_OVERRIDE")
        for path in PRODUCTION_NAV_FILES:
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, text, f"{path} exposes forbidden map selection token {token}")
        for path in SCRIPTS.rglob("*.sh"):
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, text, f"{path} exposes forbidden map selection token {token}")

    def test_batch_scene_entry_required_inputs_match_fixed_path(self):
        text = (RUNTIME / "utils/batch_scene_entry.sh").read_text(encoding="utf-8")
        match = re.search(r"for rel in ([^;]+); do", text)
        self.assertIsNotNone(match)
        required = match.group(1).split()
        self.assertIn("output/mesh_surface.pcd", required)
        self.assertIn("output/3dgs.collision.glb", required)
        for kept in ("output/3dgs.ply", "output/3dgs.collision.glb"):
            self.assertIn(kept, required)
        for gone in ("output/3dgs.pcd", "output/3dgs.occ", "output/3dgs_inflated.occ"):
            self.assertNotIn(gone, required)

    def test_batch_scene_entry_checks_inputs_before_collection_and_never_writes_scene(self):
        text = (RUNTIME / "utils/batch_scene_entry.sh").read_text(encoding="utf-8")
        check_index = text.index("missing scene input")
        self.assertLess(check_index, text.index("runtime/scene.sh"))
        self.assertNotIn('> "$SCENE_DIR', text)
        self.assertNotIn('rm -rf "$SCENE_DIR', text)

    def test_navigation_checks_require_nonempty_pcd(self):
        for path in (RUNTIME / "utils/run_super.sh",):
            text = path.read_text(encoding="utf-8")
            self.assertIn('[ ! -s "$PCD_FILE" ]', text, str(path))
        batch_entry_text = (RUNTIME / "utils/batch_scene_entry.sh").read_text(encoding="utf-8")
        self.assertIn('[ -s "$SCENE_DIR/$rel" ]', batch_entry_text)

    def test_super_and_lidar_share_the_same_fixed_path(self):
        super_text = (RUNTIME / "utils/run_super.sh").read_text(encoding="utf-8")
        self.assertIn('PCD_FILE="$SCENE_DIR/output/mesh_surface.pcd"', super_text)
        self.assertIn('PERFECT_DRONE_PCD_ARGS=("_pcd_path:=$PCD_FILE")', super_text)
        self.assertIn('--pcd "$PCD_FILE"', super_text)
        self.assertIn('mesh_surface.pcd', (
            RUNTIME / "renderer_service/commands.py").read_text(encoding="utf-8"))

    def test_scene_plan_inputs_replace_old_pcd(self):
        module = load_scene_plan_module()
        self.assertIn("output/mesh_surface.pcd", module.INPUT_FILES)
        self.assertIn("output/3dgs.collision.glb", module.INPUT_FILES)
        self.assertNotIn("output/3dgs.pcd", module.INPUT_FILES)
        self.assertNotIn("output/3dgs.occ", module.INPUT_FILES)
        self.assertNotIn("output/3dgs_inflated.occ", module.INPUT_FILES)
        self.assertIn("output/3dgs.ply", module.INPUT_FILES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "tasks"
            tasks.mkdir()
            (tasks / "all_tasks.txt").write_text(
                "Group 1\n0 0 0 0 0 0 0\n1 0 0 0 0 0 0\n2 0 0 0 0 0 0\n",
                encoding="utf-8",
            )
            (tasks / "prompts.txt").write_text("Group 1\nprompt\n", encoding="utf-8")
            (tasks / "offset.txt").write_text("0 0 0\n", encoding="utf-8")
            scene = root / "InteriorGS" / "scene_a"
            write_required_scene(scene, mesh_pcd=True)

            plan = module.build(
                tasks_dir=tasks,
                plan_out=root / "plan.json",
                scene_dir=scene,
                scene_key="key",
                target_type="point",
                yaw_mode="LOOK_TARGET",
                discrete=True,
                targets_num=2,
                groups_requested=1,
            )
            self.assertIn("output/mesh_surface.pcd", plan["inputs"])
            self.assertIn("sha256", plan["inputs"]["output/mesh_surface.pcd"])
            self.assertNotIn("missing", plan["inputs"]["output/mesh_surface.pcd"])
            self.assertIn("output/3dgs.collision.glb", plan["inputs"])
            self.assertIn("sha256", plan["inputs"]["output/3dgs.collision.glb"])
            self.assertNotIn("missing", plan["inputs"]["output/3dgs.collision.glb"])
            self.assertNotIn("output/3dgs.pcd", plan["inputs"])
            self.assertNotIn("output/3dgs.occ", plan["inputs"])
            self.assertEqual(module.validate(root / "plan.json", tasks), [])

    def test_old_frozen_plan_with_occ_inputs_still_validates(self):
        module = load_scene_plan_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "tasks"
            tasks.mkdir()
            (tasks / "all_tasks.txt").write_text(
                "Group 1\n0 0 0 0 0 0 0\n1 0 0 0 0 0 0\n",
                encoding="utf-8",
            )
            (tasks / "prompts.txt").write_text("Group 1\nprompt\n", encoding="utf-8")
            scene = root / "InteriorGS" / "scene_a"
            write_required_scene(scene, mesh_pcd=True)

            module.build(
                tasks_dir=tasks,
                plan_out=root / "plan.json",
                scene_dir=scene,
                scene_key="key",
                target_type="point",
                yaw_mode="LOOK_TARGET",
                discrete=True,
                targets_num=1,
                groups_requested=1,
            )
            plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
            plan["inputs"] = {
                "output/3dgs.occ": {"size": 3, "sha256": "a"},
                "output/3dgs_inflated.occ": {"size": 3, "sha256": "b"},
            }
            (root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            self.assertEqual(module.validate(root / "plan.json", tasks), [])


class SceneCleanupTests(unittest.TestCase):
    def make_sandbox(self, container_exit, collect_exit=0, clean_tmp=False):
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        script = write_sandbox_scripts(
            root, container_exit=container_exit, collect_exit=collect_exit)
        config = root / "pipelines/scene2data/configs/base.yaml"
        text = config.read_text(encoding="utf-8")
        text = re.sub(
            r"^  clean_tmp:.*$",
            "  clean_tmp: %s" % ("true" if clean_tmp else "false"),
            text, count=1, flags=re.M)
        config.write_text(text, encoding="utf-8")
        scene = root / "datasets" / "InteriorGS" / "scene_a"
        scene.mkdir(parents=True)
        write_required_scene(scene, mesh_pcd=True)
        return tmp, root, script, scene

    def run_collect(self, root, script):
        env = os.environ.copy()
        env["PATH"] = f"{root / 'bin'}:{os.environ['PATH']}"
        return subprocess.run(
            ["bash", str(script)],
            env=env, capture_output=True, text=True,
        )

    def test_clean_tmp_removes_output_after_success(self):
        tmp, root, script, scene = self.make_sandbox(
            container_exit=0, clean_tmp=True)
        self.addCleanup(tmp.cleanup)
        result = self.run_collect(root, script)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((scene / "3dgs.ply").is_file())
        self.assertFalse((scene / "output").exists())

    def test_without_clean_tmp_keeps_output(self):
        tmp, root, script, scene = self.make_sandbox(container_exit=0)
        self.addCleanup(tmp.cleanup)
        result = self.run_collect(root, script)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((scene / "3dgs.ply").is_file())
        link = scene / "output" / "3dgs.ply"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), "../3dgs.ply")

    def test_clean_tmp_keeps_output_when_collection_fails(self):
        tmp, root, script, scene = self.make_sandbox(
            container_exit=0, collect_exit=1, clean_tmp=True)
        self.addCleanup(tmp.cleanup)
        result = self.run_collect(root, script)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertTrue((scene / "3dgs.ply").is_file())
        self.assertTrue((scene / "output" / "3dgs.ply").exists())

    def test_clean_tmp_migrates_legacy_output_ply(self):
        tmp, root, script, scene = self.make_sandbox(
            container_exit=0, clean_tmp=True)
        self.addCleanup(tmp.cleanup)
        (scene / "3dgs.ply").unlink()
        output_ply = scene / "output" / "3dgs.ply"
        output_ply.unlink()
        output_ply.write_bytes(b"ply\n")

        result = self.run_collect(root, script)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((scene / "3dgs.ply").is_file())
        self.assertFalse((scene / "output").exists())

    def test_scene_entry_ready_accepts_scene_root_ply(self):
        tmp, root, script, scene = self.make_sandbox(container_exit=1)
        self.addCleanup(tmp.cleanup)

        result = self.run_collect(root, script)

        preprocess_log = root / "preprocess.log"
        self.assertFalse(
            preprocess_log.exists() and preprocess_log.read_text().strip(),
            result.stdout + result.stderr,
        )


if __name__ == "__main__":
    unittest.main()
