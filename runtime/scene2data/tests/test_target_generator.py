"""GLB-only 目标点生成器：CLI 契约、安全筛选、连通性与终止行为。"""

import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = REPO_ROOT / "runtime/scene2data/tools/targets_generator"
VENV_PYTHON = Path(
    os.environ.get(
        "ZW_TARGET_TEST_PYTHON",
        str(REPO_ROOT / "runtime/scene2data/.venv/bin/python"),
    )
)
MAIN = TOOL_DIR / "main.py"

sys.path.insert(0, str(TOOL_DIR))
import main as generator_main  # noqa: E402
import mesh_grid  # noqa: E402
import utils  # noqa: E402

PROMPT_RE = re.compile(r"^Move to \((-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\)$")


def quad(corners):
    return trimesh.Trimesh(
        vertices=np.asarray(corners, dtype=np.float64),
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )


def write_glb(path, meshes):
    scene = trimesh.Scene()
    for index, mesh in enumerate(meshes):
        scene.add_geometry(mesh, node_name=f"node{index}", geom_name=f"geom{index}")
    scene.export(str(path))


def room_mesh(size=12.0, height=4.0, z0=0.0):
    box = trimesh.creation.box(extents=[size, size, height])
    box.apply_translation([0.0, 0.0, z0 + height / 2.0])
    return box


def wall_room_mesh(size=12.0, height=4.0):
    wall = trimesh.creation.box(extents=[0.2, size, height])
    wall.apply_translation([0.0, 0.0, height / 2.0])
    return [room_mesh(size=size, height=height), wall]


def slab_room_mesh(size=4.0, height=4.0):
    half = size / 2.0
    planes = [
        quad([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]])
        for z in np.arange(1.0, 2.01, 0.1)
    ]
    return [room_mesh(size=size, height=height)] + planes


def make_scene(root, name, meshes):
    scene = root / name / "InteriorGS" / "scene_a"
    output = scene / "output"
    output.mkdir(parents=True)
    write_glb(output / "3dgs.collision.glb", meshes)
    return scene


def run_cli(scene, tasks_dir, *, groups=1, targets=2, timeout="30", seed=0,
            process_timeout=60):
    code = (
        "import random, sys\n"
        f"sys.path.insert(0, {str(TOOL_DIR)!r})\n"
        f"random.seed({seed})\n"
        "import main\n"
        "sys.argv = ['main.py', '--groups-num', %r, '--targets-num', %r, "
        "'--scene-path', %r, '--tasks-path', %r, '--start-id', '1', '--timeout', %r]\n"
        "sys.exit(main.main())\n"
    ) % (str(groups), str(targets), str(scene), str(tasks_dir), str(timeout))
    return subprocess.run(
        [str(VENV_PYTHON), "-c", code],
        capture_output=True,
        text=True,
        timeout=process_timeout,
    )


def parse_tasks(path):
    groups = []
    current = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("Group "):
            current = {"group_id": int(line.split()[1]), "start": None, "targets": []}
            groups.append(current)
        elif line.strip() and current is not None:
            values = [float(v) for v in line.split()]
            if current["start"] is None:
                current["start"] = values
            else:
                current["targets"].append(values)
    return groups


def parse_prompts(path):
    groups = []
    current = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("Group "):
            current = {"group_id": int(line.split()[1]), "moves": []}
            groups.append(current)
        elif current is not None:
            match = PROMPT_RE.match(line)
            if match:
                current["moves"].append(tuple(float(v) for v in match.groups()))
    return groups


def load_grid(scene):
    ctx = mesh_grid.load_mesh_grid(str(scene))
    utils.prepare_navigation_space(ctx)
    return ctx


class GeneratorCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_generates_parseable_group_from_glb_only(self):
        scene = make_scene(self.root, "open", [room_mesh()])
        tasks = self.root / "tasks"
        result = run_cli(scene, tasks)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertEqual(len(groups), 1)
        group = groups[0]
        self.assertEqual(group["group_id"], 1)
        self.assertIsNotNone(group["start"])
        self.assertEqual(len(group["start"]), 6)
        self.assertEqual(len(group["targets"]), 2)
        for target in group["targets"]:
            self.assertEqual(len(target), 7)

        prompts = parse_prompts(tasks / "prompts.txt")
        self.assertEqual(len(prompts), 1)
        self.assertEqual(prompts[0]["group_id"], 1)
        self.assertEqual(len(prompts[0]["moves"]), 2)
        for move, target in zip(prompts[0]["moves"], group["targets"]):
            np.testing.assert_allclose(move, target[:3], atol=0.006)

        positions = [group["start"][:3]] + [target[:3] for target in group["targets"]]
        for pos in positions:
            self.assertGreaterEqual(pos[2], 1.0)
            self.assertLessEqual(pos[2], 2.0)
        for target in group["targets"]:
            self.assertTrue(np.isfinite(target[6]))

        output = scene / "output"
        self.assertEqual(
            sorted(path.name for path in output.iterdir()), ["3dgs.collision.glb"]
        )

    def test_cli_ignores_corrupt_occ_and_pcd(self):
        clean = make_scene(self.root, "clean", [room_mesh()])
        polluted = make_scene(self.root, "polluted", [room_mesh()])
        garbage = {
            "3dgs.occ": b"garbage-occ",
            "3dgs_inflated.occ": b"garbage-occ",
            "3dgs.pcd": b"garbage-pcd",
            "mesh_surface.pcd": b"garbage-pcd",
        }
        for name, content in garbage.items():
            (polluted / "output" / name).write_bytes(content)

        clean_tasks = self.root / "clean_tasks"
        polluted_tasks = self.root / "polluted_tasks"
        first = run_cli(clean, clean_tasks, seed=7)
        second = run_cli(polluted, polluted_tasks, seed=7)
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual(
            (clean_tasks / "all_tasks.txt").read_bytes(),
            (polluted_tasks / "all_tasks.txt").read_bytes(),
        )
        self.assertEqual(
            (clean_tasks / "prompts.txt").read_bytes(),
            (polluted_tasks / "prompts.txt").read_bytes(),
        )
        for name, content in garbage.items():
            self.assertEqual((polluted / "output" / name).read_bytes(), content)

    def test_cli_map_error_exits_nonzero_without_task_files(self):
        missing = self.root / "missing" / "InteriorGS" / "scene_a"
        (missing / "output").mkdir(parents=True)
        corrupt = self.root / "corrupt" / "InteriorGS" / "scene_a"
        (corrupt / "output").mkdir(parents=True)
        (corrupt / "output" / "3dgs.collision.glb").write_bytes(b"not a glb")

        for label, scene in (("missing", missing), ("corrupt", corrupt)):
            with self.subTest(label=label):
                tasks = self.root / f"{label}_tasks"
                result = run_cli(scene, tasks)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse((tasks / "all_tasks.txt").exists())
                self.assertFalse((tasks / "prompts.txt").exists())

    def test_cli_timeout_writes_shortfall_without_hanging(self):
        scene = make_scene(self.root, "timeout", [room_mesh()])
        tasks = self.root / "timeout_tasks"
        started = time.monotonic()
        result = run_cli(scene, tasks, timeout="0.001", process_timeout=20)
        elapsed = time.monotonic() - started
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertLess(elapsed, 20.0)
        self.assertTrue((tasks / "all_tasks.txt").exists())
        self.assertEqual(parse_tasks(tasks / "all_tasks.txt"), [])

    def test_wall_separated_groups_stay_on_one_side(self):
        scene = make_scene(self.root, "wall", wall_room_mesh())
        tasks = self.root / "wall_tasks"
        result = run_cli(scene, tasks, groups=2, targets=2, seed=0)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertGreaterEqual(len(groups), 1)
        for group in groups:
            xs = [group["start"][0]] + [target[0] for target in group["targets"]]
            self.assertTrue(
                all(x < 0.0 for x in xs) or all(x > 0.0 for x in xs),
                f"group crossed wall: {xs}",
            )


class GeneratorConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.scene = make_scene(cls.root, "constraints", [room_mesh()])
        cls.ctx = load_grid(cls.scene)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_generated_points_satisfy_safety_height_and_connectivity(self):
        random.seed(0)
        generator = generator_main.PointTarget(2, self.ctx)
        path = generator.generate_targets_path()
        self.assertEqual(len(path), 3)

        disturb = [0.20, 0.20, 0.0]
        for node in path:
            pos = node["pos"]
            self.assertGreaterEqual(float(pos[2]), 1.0)
            self.assertLessEqual(float(pos[2]), 2.0)
            self.assertTrue(utils.is_point_safe(pos, self.ctx), pos)
            self.assertTrue(utils.is_disturb_zone_safe(pos, disturb, self.ctx), pos)

        for first, second in zip(path, path[1:]):
            self.assertTrue(
                utils.are_points_connected(first["pos"], second["pos"], self.ctx)
            )

    def test_start_pool_respects_actual_height_bounds(self):
        random.seed(3)
        zs = []
        for _ in range(100):
            pos = utils.sample_start_position(self.ctx)
            if pos is None:
                break
            zs.append(float(pos[2]))
        self.assertGreater(len(zs), 0)
        self.assertGreaterEqual(min(zs), 1.0)
        self.assertLessEqual(max(zs), 2.0)


class GeneratorTerminationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def assert_terminates_without_groups(self, scene, label):
        tasks = self.root / f"{label}_tasks"
        started = time.monotonic()
        result = run_cli(scene, tasks, groups=1, targets=1, timeout="120",
                         process_timeout=30)
        elapsed = time.monotonic() - started
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertLess(elapsed, 30.0)
        self.assertTrue((tasks / "all_tasks.txt").exists())
        self.assertEqual(parse_tasks(tasks / "all_tasks.txt"), [])

    def test_empty_start_pool_terminates(self):
        scene = make_scene(self.root, "slab", slab_room_mesh())
        self.assert_terminates_without_groups(scene, "slab")

    def test_height_range_outside_grid_terminates(self):
        scene = make_scene(self.root, "high", [room_mesh(size=4.0, height=4.0, z0=10.0)])
        self.assert_terminates_without_groups(scene, "high")


if __name__ == "__main__":
    unittest.main()
