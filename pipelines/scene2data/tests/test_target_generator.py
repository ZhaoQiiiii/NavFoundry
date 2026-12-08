"""GLB-only 目标点生成器：CLI 契约、安全筛选、连通性与终止行为。"""

import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = REPO_ROOT / "pipelines/scene2data/tools/targets_generator"
VENV_PYTHON = Path(
    os.environ.get(
        "TARGET_TEST_PYTHON",
        str(REPO_ROOT / "pipelines/scene2data/.venv/bin/python"),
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


def floor_quad(x0, x1, y0, y1, z=0.0):
    return [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]


def wall_x_quad(x, y0, y1, z0, z1):
    return [[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]]


def wall_y_quad(y, x0, x1, z0, z1):
    return [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]


def quads_mesh(quads):
    vertices = []
    faces = []
    for corners in quads:
        base = len(vertices)
        vertices.extend(corners)
        faces.append([base, base + 1, base + 2])
        faces.append([base, base + 2, base + 3])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def room_shell_mesh(half=2.0, height=3.0, floor=True, omit_east=False):
    quads = []
    if floor:
        quads.append(floor_quad(-half, half, -half, half))
    quads.extend(
        [
            wall_y_quad(-half, -half, half, 0.0, height),
            wall_y_quad(half, -half, half, 0.0, height),
            wall_x_quad(-half, -half, half, 0.0, height),
        ]
    )
    if not omit_east:
        quads.append(wall_x_quad(half, -half, half, 0.0, height))
    return quads_mesh(quads)


def room_walls_quads(half_x=2.0, half_y=2.0, height=3.0):
    return [
        wall_y_quad(-half_y, -half_x, half_x, 0.0, height),
        wall_y_quad(half_y, -half_x, half_x, 0.0, height),
        wall_x_quad(-half_x, -half_y, half_y, 0.0, height),
        wall_x_quad(half_x, -half_y, half_y, 0.0, height),
    ]


def make_scene(root, name, meshes):
    scene = root / name / "InteriorGS" / "scene_a"
    output = scene / "output"
    output.mkdir(parents=True)
    write_glb(output / "3dgs.collision.glb", meshes)
    return scene


def run_cli(scene, tasks_dir, *, groups=1, targets=2, timeout="30", seed=0,
            process_timeout=60, exclude_file=None, start_pos=None,
            start_yaw=None):
    exclude_arg = ""
    if exclude_file is not None:
        exclude_arg = ", '--exclude-file', %r" % str(exclude_file)
    if start_pos is not None:
        exclude_arg += ", '--start-pos', %r, %r, %r" % tuple(
            str(value) for value in start_pos)
    if start_yaw is not None:
        exclude_arg += ", '--start-yaw', %r" % str(float(start_yaw))
    code = (
        "import random, sys\n"
        f"sys.path.insert(0, {str(TOOL_DIR)!r})\n"
        f"random.seed({seed})\n"
        "import main\n"
        "sys.argv = ['main.py', '--groups-num', %r, '--targets-num', %r, "
        "'--scene-path', %r, '--tasks-path', %r, '--start-id', '1', '--timeout', %r%s]\n"
        "sys.exit(main.main())\n"
    ) % (str(groups), str(targets), str(scene), str(tasks_dir), str(timeout),
         exclude_arg)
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

    def test_cli_uses_explicit_resume_start(self):
        scene = make_scene(self.root, "open_resume", [room_mesh(size=12.0)])
        tasks = self.root / "tasks_resume"
        result = run_cli(
            scene, tasks, groups=1, targets=2, seed=5,
            start_pos=(0.0, 0.0, 1.5), start_yaw=0.7)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertEqual(len(groups), 1)
        start = groups[0]["start"]
        self.assertLess(
            np.linalg.norm(np.asarray(start[:3]) - np.asarray([0.0, 0.0, 1.5])),
            0.2)
        self.assertAlmostEqual(start[5], 0.7)

    def test_cli_excludes_historical_failure_regions(self):
        scene = make_scene(self.root, "open_exclude", [room_mesh(size=12.0)])
        tasks = self.root / "tasks_exclude"
        failures = self.root / "failures.jsonl"
        failures.write_text(
            json.dumps({
                "target": {"x": 0.0, "y": 0.0, "z": 1.5},
                "radius_m": 2.5,
            }) + "\n",
            encoding="utf-8",
        )
        result = run_cli(
            scene, tasks, groups=1, targets=5, seed=3,
            exclude_file=failures)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]["targets"]), 5)
        for target in groups[0]["targets"]:
            distance = math.hypot(target[0], target[1])
            self.assertGreaterEqual(distance, 2.5 - 1e-6,
                                    f"target inside failure region: {target}")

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

    def test_written_tasks_satisfy_domain_and_connectivity(self):
        scene = make_scene(self.root, "written", [room_shell_mesh()])
        tasks = self.root / "written_tasks"
        result = run_cli(scene, tasks, groups=2, targets=2, seed=5)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertGreaterEqual(len(groups), 1)
        ctx = load_grid(scene)
        min_dist, max_dist = utils.calc_distance_constraints(ctx)

        for group in groups:
            positions = [group["start"][:3]] + [target[:3] for target in group["targets"]]
            for pos in positions:
                self.assertGreaterEqual(pos[2], 1.0)
                self.assertLessEqual(pos[2], 2.0)
                self.assertTrue(utils.is_point_safe(pos, ctx), pos)
                self.assertTrue(
                    utils.is_disturb_zone_safe(pos, [0.2, 0.2, 0.0], ctx), pos
                )
            for first, second in zip(positions, positions[1:]):
                distance = float(np.linalg.norm(np.array(second) - np.array(first)))
                self.assertGreaterEqual(distance, min_dist)
                self.assertLessEqual(distance, max_dist)
                self.assertTrue(utils.are_points_connected(first, second, ctx))
                self.assertTrue(utils.segment_is_safe(first, second, ctx))

    def test_segment_is_safe_rejects_wall_crossing(self):
        scene = make_scene(self.root, "segment_wall", wall_room_mesh())
        ctx = load_grid(scene)
        self.assertFalse(
            utils.segment_is_safe((-2.0, 0.0, 1.5), (2.0, 0.0, 1.5), ctx))

    def test_segment_is_safe_accepts_open_room(self):
        scene = make_scene(self.root, "segment_open", [room_shell_mesh()])
        ctx = load_grid(scene)
        self.assertTrue(
            utils.segment_is_safe((-1.0, 0.0, 1.5), (1.0, 0.0, 1.5), ctx))

    def test_max_target_distance_is_capped(self):
        scene = make_scene(self.root, "distance_cap", [room_mesh()])
        ctx = load_grid(scene)
        min_dist, max_dist = utils.calc_distance_constraints(ctx)
        self.assertEqual(utils.MAX_TARGET_DISTANCE_M, 4.5)
        self.assertLessEqual(max_dist, utils.MAX_TARGET_DISTANCE_M)
        self.assertGreaterEqual(max_dist, min_dist)

    def test_distance_cap_stays_valid_in_small_room(self):
        scene = make_scene(
            self.root, "distance_cap_small", [room_shell_mesh(half=2.0)])
        ctx = load_grid(scene)
        min_dist, max_dist = utils.calc_distance_constraints(ctx)
        self.assertLessEqual(max_dist, utils.MAX_TARGET_DISTANCE_M)
        self.assertGreaterEqual(max_dist, min_dist)

        tasks = self.root / "distance_cap_small_tasks"
        result = run_cli(scene, tasks, groups=1, targets=1, seed=0)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertEqual(len(groups), 1)
        positions = [groups[0]["start"][:3]]
        positions += [target[:3] for target in groups[0]["targets"]]
        for first, second in zip(positions, positions[1:]):
            distance = float(np.linalg.norm(np.array(second) - np.array(first)))
            self.assertLessEqual(distance, max_dist)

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

    def test_random_targets_use_safe_voxels(self):
        random.seed(11)
        generator = generator_main.PointTarget(2, self.ctx)
        pool = self.ctx["target_pool"]
        self.assertGreater(len(pool), 0)
        pool_set = {tuple(int(value) for value in row) for row in pool}

        for _ in range(200):
            pos = generator.generate_random_point()
            self.assertIsNotNone(pos)
            index = utils.world_to_grid(pos, self.ctx)
            self.assertIn(index, pool_set)
            self.assertGreaterEqual(float(pos[2]), 1.0)
            self.assertLessEqual(float(pos[2]), 2.0)

    def test_generated_path_is_normalized_to_three_decimals(self):
        ctx = dict(self.ctx)
        for key in (
            "start_pool",
            "start_pool_idx",
            "used_start_positions",
            "tried_this_group",
            "seen_orders",
        ):
            ctx.pop(key, None)

        random.seed(21)
        path = generator_main.PointTarget(2, ctx).generate_targets_path()
        self.assertEqual(len(path), 3)
        for node in path:
            for value in node["pos"]:
                self.assertEqual(value, float(f"{value:.3f}"))

    def test_backtracking_retries_beyond_one_hundred_attempts(self):
        reference_ctx = dict(self.ctx)
        for key in (
            "start_pool",
            "start_pool_idx",
            "used_start_positions",
            "tried_this_group",
            "seen_orders",
        ):
            reference_ctx.pop(key, None)
        random.seed(0)
        reference = generator_main.PointTarget(
            2, reference_ctx
        ).generate_targets_path()
        self.assertEqual(len(reference), 3)
        start, first, second = (node["pos"] for node in reference)

        ctx = dict(self.ctx)
        for key in (
            "start_pool",
            "start_pool_idx",
            "used_start_positions",
            "tried_this_group",
            "seen_orders",
        ):
            ctx.pop(key, None)
        ctx["start_pool"] = [list(start)]
        generator = generator_main.PointTarget(2, ctx)
        calls = {"count": 0}

        def fake_generate_random_point():
            calls["count"] += 1
            if calls["count"] < 101:
                return [0.0, 0.0, 0.0]
            if calls["count"] == 101:
                return list(first)
            return list(second)

        with mock.patch.object(
            generator, "generate_random_point", side_effect=fake_generate_random_point
        ):
            path = generator.generate_targets_path()

        self.assertEqual(calls["count"], 102)
        self.assertEqual(len(path), 3)

    def test_empty_target_pool_stops_backtracking(self):
        ctx = dict(self.ctx)
        ctx["target_pool"] = np.empty((0, 3), dtype=np.int64)
        for key in ("start_pool", "start_pool_idx", "used_start_positions", "tried_this_group"):
            ctx.pop(key, None)

        generator = generator_main.PointTarget(2, ctx)
        self.assertIsNone(generator.generate_random_point())
        self.assertEqual(generator.generate_targets_path(), [])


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


class ZeroDomainCliTests(unittest.TestCase):
    """合法但不可使用的几何产生不足输出，而不是 GLB 解析错误。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def assert_shortfall(self, scene, label, reason_fragment):
        tasks = self.root / f"{label}_tasks"
        result = run_cli(
            scene, tasks, groups=1, targets=1, timeout="30", process_timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((tasks / "all_tasks.txt").exists())
        self.assertEqual(parse_tasks(tasks / "all_tasks.txt"), [])
        self.assertIn("无可用导航域", result.stdout)
        self.assertIn(reason_fragment, result.stdout)

    def test_open_floor_preserves_support_domain(self):
        scene = make_scene(
            self.root, "open_floor", [quads_mesh([floor_quad(-2.0, 2.0, -2.0, 2.0)])]
        )
        ctx = load_grid(scene)
        self.assertGreater(ctx["boundary_stats"]["navigation_voxels"], 0)
        self.assertEqual(ctx["boundary_stats"]["floor_layer"], 0)
        self.assertGreater(int(ctx["navigation_mask"].sum()), 0)

        tasks = self.root / "open_floor_tasks"
        result = run_cli(
            scene, tasks, groups=1, targets=1, timeout="30", process_timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("来源=dominant_floor_coverage", result.stdout)

    def test_missing_wall_preserves_support_domain(self):
        scene = make_scene(
            self.root, "missing_wall", [room_shell_mesh(omit_east=True)]
        )
        ctx = load_grid(scene)
        self.assertGreater(ctx["boundary_stats"]["navigation_voxels"], 0)
        self.assertEqual(ctx["boundary_stats"]["floor_layer"], 0)

        tasks = self.root / "missing_wall_tasks"
        result = run_cli(
            scene, tasks, groups=1, targets=1, timeout="30", process_timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("来源=dominant_floor_coverage", result.stdout)

    def test_no_valid_floor_layer_has_no_domain(self):
        scene = make_scene(self.root, "no_floor", [room_shell_mesh(floor=False)])
        self.assert_shortfall(scene, "no_floor", "没有水平三角形")

    def test_space_eliminated_by_clearance_reports_shortfall(self):
        corridor = quads_mesh(
            [
                floor_quad(-1.0, 1.0, -0.3, 0.3),
                wall_y_quad(-0.3, -1.0, 1.0, 0.0, 3.0),
                wall_y_quad(0.3, -1.0, 1.0, 0.0, 3.0),
                wall_x_quad(-1.0, -0.3, 0.3, 0.0, 3.0),
                wall_x_quad(1.0, -0.3, 0.3, 0.0, 3.0),
            ]
        )
        scene = make_scene(self.root, "corridor", [corridor])
        self.assert_shortfall(scene, "corridor", "完全排除")


class EndToEndDomainTests(unittest.TestCase):
    """完整 GLB → 域推断 → 选点 → 文本回读的确定性几何断言。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def positions_of(self, groups):
        positions = []
        for group in groups:
            positions.append(group["start"][:3])
            positions.extend(target[:3] for target in group["targets"])
        return positions

    def assert_point_and_zone_valid(self, ctx, positions):
        for pos in positions:
            self.assertGreaterEqual(pos[2], 1.0)
            self.assertLessEqual(pos[2], 2.0)
            self.assertTrue(utils.is_point_safe(pos, ctx), pos)
            self.assertTrue(
                utils.is_disturb_zone_safe(pos, [0.2, 0.2, 0.0], ctx), pos
            )

    def test_outdoor_floor_tasks_stay_within_support_coverage(self):
        quads = room_walls_quads() + [
            floor_quad(-2.0, 2.0, -2.0, 2.0),
            floor_quad(2.0, 3.5, -2.0, 2.0),  # 地板延伸到围合之外
        ]
        scene = make_scene(self.root, "outdoor_floor", [quads_mesh(quads)])
        tasks = self.root / "outdoor_floor_tasks"
        result = run_cli(scene, tasks, groups=1, targets=2, seed=0)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertEqual(len(groups), 1)
        ctx = load_grid(scene)
        positions = self.positions_of(groups)
        self.assert_point_and_zone_valid(ctx, positions)
        for pos in positions:
            index = utils.world_to_grid(pos, ctx)
            self.assertTrue(ctx["navigation_mask"][index], pos)
        for first, second in zip(positions, positions[1:]):
            self.assertTrue(utils.are_points_connected(first, second, ctx))

        # 覆盖终止之外与完整扰动越界仍拒绝
        self.assertFalse(utils.is_point_safe([4.0, 0.0, 1.5], ctx))
        self.assertFalse(utils.is_disturb_zone_safe([3.3, 0.0, 1.5], [0.2, 0.2, 0.0], ctx))
        # 墙体仍阻断室内与墙外地板的穿越
        self.assertFalse(
            utils.are_points_connected([-1.5, 0.0, 1.5], [2.6, 0.0, 1.5], ctx)
        )

    def test_l_shaped_room_rejects_missing_corner(self):
        # GLB 坐标经 SPLAT_TO_WORLD 翻转 X/Y：GLB 的 SW 缺角在世界帧为 NE 缺角
        l_floor = [
            floor_quad(-2.0, 2.0, 0.0, 2.0),
            floor_quad(0.0, 2.0, -2.0, 0.0),
        ]
        scene = make_scene(
            self.root, "l_room", [quads_mesh(room_walls_quads() + l_floor)]
        )
        tasks = self.root / "l_room_tasks"
        result = run_cli(scene, tasks, groups=2, targets=2, seed=1)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertGreaterEqual(len(groups), 1)
        ctx = load_grid(scene)
        missing_index = utils.world_to_grid((1.0, 1.0, 1.5), ctx)
        self.assertFalse(ctx["navigation_mask"][missing_index])

        positions = self.positions_of(groups)
        self.assert_point_and_zone_valid(ctx, positions)
        for pos in positions:
            self.assertFalse(pos[0] > 0.05 and pos[1] > 0.05, pos)

    def test_open_exterior_door_produces_tasks(self):
        east_wall = [
            wall_x_quad(2.0, -2.0, -0.5, 0.0, 3.0),
            wall_x_quad(2.0, 0.5, 2.0, 0.0, 3.0),
            wall_x_quad(2.0, -0.5, 0.5, 2.5, 3.0),
        ]
        quads = [
            floor_quad(-2.0, 2.0, -2.0, 2.0),
            wall_y_quad(-2.0, -2.0, 2.0, 0.0, 3.0),
            wall_y_quad(2.0, -2.0, 2.0, 0.0, 3.0),
            wall_x_quad(-2.0, -2.0, 2.0, 0.0, 3.0),
        ] + east_wall
        scene = make_scene(self.root, "open_door", [quads_mesh(quads)])
        tasks = self.root / "open_door_tasks"
        result = run_cli(scene, tasks, groups=1, targets=1, seed=0)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertEqual(len(groups), 1)
        ctx = load_grid(scene)
        positions = self.positions_of(groups)
        self.assert_point_and_zone_valid(ctx, positions)
        for first, second in zip(positions, positions[1:]):
            self.assertTrue(utils.are_points_connected(first, second, ctx))

    def test_two_rooms_with_internal_door_preserve_domain(self):
        quads = room_walls_quads(half_x=3.0, half_y=2.0) + [
            floor_quad(-3.0, 3.0, -2.0, 2.0),
            wall_x_quad(0.0, -2.0, -0.9, 0.0, 3.0),
            wall_x_quad(0.0, 0.9, 2.0, 0.0, 3.0),
            wall_x_quad(0.0, -0.9, 0.9, 2.5, 3.0),
        ]
        scene = make_scene(self.root, "two_rooms", [quads_mesh(quads)])
        ctx = load_grid(scene)

        self.assertEqual(
            ctx["boundary_stats"]["domain_source"], "dominant_floor_coverage"
        )
        self.assertEqual(ctx["boundary_stats"]["domain_components"], 1)
        left = [-1.5, 0.0, 1.55]
        right = [1.5, 0.0, 1.55]
        self.assertTrue(utils.is_point_safe(left, ctx))
        self.assertTrue(utils.is_point_safe(right, ctx))
        self.assertTrue(utils.are_points_connected(left, right, ctx))

        tasks = self.root / "two_rooms_tasks"
        result = run_cli(scene, tasks, groups=2, targets=2, seed=2)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        groups = parse_tasks(tasks / "all_tasks.txt")
        self.assertGreaterEqual(len(groups), 1)
        for group in groups:
            positions = [group["start"][:3]] + [
                target[:3] for target in group["targets"]
            ]
            self.assert_point_and_zone_valid(ctx, positions)
            for first, second in zip(positions, positions[1:]):
                self.assertTrue(utils.are_points_connected(first, second, ctx))


if __name__ == "__main__":
    unittest.main()
