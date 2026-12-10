"""mesh_to_pcd 的几何、确定性、缓存与预处理行为。"""

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
MESH_TO_PCD = REPO_ROOT / "pipelines/scene2data/tools/splat-transform_tools/mesh_to_pcd.py"
PREPROCESS = REPO_ROOT / "pipelines/scene2data/runtime/utils/preprocess.sh"
VENV_PYTHON = REPO_ROOT / "pipelines/scene2data/.venv/bin/python"

PLAIN_PLY = (
    b"ply\nformat binary_little_endian 1.0\n"
    b"element vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
    b"end_header\n"
)
COMPRESSED_PLY = (
    b"ply\nformat binary_little_endian 1.0\n"
    b"element chunk 1\nproperty float min_x\n"
    b"element vertex 1\nproperty uint packed_position\n"
    b"end_header\n"
)


def load_mesh_module():
    spec = importlib.util.spec_from_file_location("mesh_to_pcd_under_test", MESH_TO_PCD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_glb(path, meshes):
    """meshes: list of (trimesh.Trimesh, 4x4 transform or None)。"""
    scene = trimesh.Scene()
    for index, (mesh, transform) in enumerate(meshes):
        scene.add_geometry(
            mesh,
            node_name=f"node{index}",
            geom_name=f"geom{index}",
            transform=transform,
        )
    scene.export(str(path))


def read_pcd(path):
    raw = Path(path).read_bytes()
    marker = b"DATA binary\n"
    header_end = raw.index(marker) + len(marker)
    header = raw[:header_end].decode("ascii")
    fields = {}
    for line in header.splitlines():
        if line and not line.startswith("#") and " " in line:
            key, *values = line.split()
            fields[key] = values
    count = int(fields["POINTS"][0])
    payload = raw[header_end:]
    if len(payload) != count * 16:
        raise AssertionError(f"PCD payload {len(payload)} != {count} * 16")
    points = np.frombuffer(payload, dtype="<f4").reshape(-1, 4)
    return header, fields, points


def write_scene_tree(scene_dir, glb_source=None):
    output = scene_dir / "output"
    output.mkdir(parents=True)
    (output / "3dgs.ply").write_bytes(b"ply\n")
    (output / "3dgs_denoised.ply").write_bytes(b"ply\n")
    (output / "3dgs.voxel.json").write_text('{"nodeCount": 1}\n')
    (output / "3dgs.voxel.bin").write_bytes(b"\x00\x00\x00\x00")
    if glb_source is not None:
        shutil.copyfile(glb_source, output / "3dgs.collision.glb")
    return output


def write_fake_docker(stub_bin, glb_source, call_log):
    script = stub_bin / "docker"
    script.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = "image" ] && [ "$2" = "inspect" ]; then exit 0; fi\n'
        'if [ "$1" = "run" ]; then\n'
        f'  printf "%s\\n" "$*" >> "{call_log}"\n'
        '  out=""\n'
        '  prev=""\n'
        '  for arg in "$@"; do\n'
        '    if [ "$prev" = "-v" ]; then\n'
        '      case "$arg" in\n'
        f'        *:/output) out="${{arg%:/output}}" ;;\n'
        '      esac\n'
        '    fi\n'
        '    prev="$arg"\n'
        '  done\n'
        '  [ -n "$out" ] && cp '
        f'"{glb_source}" "$out/3dgs.collision.glb"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class MeshGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_module()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_load_world_mesh_applies_xy_flip_to_all_nodes(self):
        first = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 1.0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        second = first.copy()
        second.apply_translation([3.0, 4.0, 5.0])
        glb = self.root / "multi.glb"
        write_glb(
            glb,
            [
                (first, None),
                (second, trimesh.transformations.translation_matrix([-1.0, 0.5, 0.0])),
            ],
        )

        splat = self.module.load_world_mesh(glb, "splat-transform")
        world = self.module.load_world_mesh(glb, "world")

        expected = [
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -2.0, 1.0],
            [-2.0, -4.5, 5.0],
            [-3.0, -4.5, 5.0],
            [-2.0, -6.5, 6.0],
        ]
        self.assertEqual(len(splat.vertices), 6)
        self.assertEqual(len(world.vertices), 6)

        def sorted_rows(values):
            array = np.asarray(values, dtype=np.float64)
            return array[np.lexsort((array[:, 2], array[:, 1], array[:, 0]))]

        np.testing.assert_allclose(sorted_rows(splat.vertices), sorted_rows(expected), atol=1e-6)
        # world 帧不再做 XY 翻转，节点变换仍然生效
        self.assertIn([2.0, 4.5, 5.0], np.asarray(world.vertices).tolist())

    def test_sample_surface_covers_large_triangle_interior(self):
        mesh = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        spacing = 0.1
        samples = self.module.sample_surface(mesh, spacing)
        self.assertEqual(samples.dtype, np.float32)
        self.assertGreater(len(samples), 0)

        # 内部点：重心坐标全部严格为正，且离三条边有一定距离
        x, y = samples[:, 0].astype(np.float64), samples[:, 1].astype(np.float64)
        interior = (x > 0.05) & (y > 0.05) & (x + y < 1.95)
        self.assertTrue(interior.any())

        # 审计网格点（非样本点）到最近样本的距离不超过 2*spacing
        axis = np.linspace(0.05, 1.95, 40)
        audit = np.array(
            [[a, b, 0.0] for a in axis for b in axis if a + b <= 1.9],
            dtype=np.float64,
        )
        from scipy.spatial import cKDTree

        distances, _ = cKDTree(samples.astype(np.float64)).query(audit)
        self.assertLessEqual(float(distances.max()), 2.0 * spacing)

        _, point_to_surface, _ = trimesh.proximity.closest_point(mesh, samples)
        self.assertLess(float(np.max(point_to_surface)), 1e-5)


class MeshConversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_mesh_module()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.mesh = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 1.0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        cls.glb = cls.root / "scene.glb"
        write_glb(cls.glb, [(cls.mesh, None)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_convert_is_byte_deterministic(self):
        first = self.root / "first.pcd"
        second = self.root / "second.pcd"
        self.module.convert(self.glb, first, "splat-transform", 0.1, 0)
        self.module.convert(self.glb, second, "splat-transform", 0.1, 0)
        self.assertEqual(first.read_bytes(), second.read_bytes())

        meta = json.loads(first.with_suffix(".meta.json").read_text())
        for key in (
            "mesh_sha256",
            "frame",
            "spacing",
            "dedup_meters",
            "algorithm",
            "point_count",
            "bounds",
            "audit",
        ):
            self.assertIn(key, meta)
        self.assertEqual(meta["frame"], "splat-transform")
        self.assertEqual(meta["point_count"], len(read_pcd(first)[2]))

    def test_convert_cache_invalidates_on_mesh_or_spacing_change(self):
        out = self.root / "cached.pcd"
        first = self.module.convert(self.glb, out, "splat-transform", 0.1, 0)
        self.assertFalse(first["cached"])
        original = out.read_bytes()

        second = self.module.convert(self.glb, out, "splat-transform", 0.1, 0)
        self.assertTrue(second["cached"])
        self.assertEqual(out.read_bytes(), original)

        changed = self.module.convert(self.glb, out, "splat-transform", 0.05, 0)
        self.assertFalse(changed["cached"])
        self.assertNotEqual(out.read_bytes(), original)
        changed_meta = json.loads(out.with_suffix(".meta.json").read_text())
        self.assertEqual(changed_meta["spacing"], 0.05)

        moved = self.mesh.copy()
        moved.apply_translation([0.137, -0.213, 0.0])
        moved_glb = self.root / "moved.glb"
        write_glb(moved_glb, [(moved, None)])
        invalidated = self.module.convert(moved_glb, out, "splat-transform", 0.05, 0)
        self.assertFalse(invalidated["cached"])
        moved_points = read_pcd(out)[2]
        self.assertLess(float(moved_points[:, 0].min()), -2.0)

    def test_convert_rejects_invalid_input_without_publishing(self):
        out = self.root / "invalid.pcd"
        with self.assertRaises(ValueError):
            self.module.convert(self.glb, out, "splat-transform", 0.0, 0)
        self.assertFalse(out.exists())

        with self.assertRaises(ValueError):
            self.module.convert(self.glb, out, "camera", 0.1, 0)
        self.assertFalse(out.exists())

        missing = self.root / "missing.glb"
        with self.assertRaises((OSError, ValueError)):
            self.module.convert(missing, out, "splat-transform", 0.1, 0)
        self.assertFalse(out.exists())

        empty = trimesh.Trimesh()
        with self.assertRaises(ValueError):
            self.module.sample_surface(empty, 0.1)

        non_finite = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan, 0.0, 0.0]],
            faces=[[0, 1, 2]],
            process=False,
        )
        with self.assertRaises(ValueError):
            self.module.sample_surface(non_finite, 0.1)

    def test_malformed_metadata_invalidates_cache(self):
        out = self.root / "malformed_meta.pcd"
        first = self.module.convert(self.glb, out, "splat-transform", 0.1, 0)
        self.assertFalse(first["cached"])
        meta_path = out.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text())
        meta["spacing"] = None
        meta_path.write_text(json.dumps(meta) + "\n")
        second = self.module.convert(self.glb, out, "splat-transform", 0.1, 0)
        self.assertFalse(second["cached"])
        self.assertGreater(out.stat().st_size, 0)

    def test_pcd_header_matches_binary_payload(self):
        out = self.root / "header.pcd"
        self.module.convert(self.glb, out, "splat-transform", 0.1, 0)
        header, fields, _ = read_pcd(out)
        self.assertIn("FIELDS x y z intensity", header)
        self.assertEqual(fields["WIDTH"], fields["POINTS"])
        self.assertEqual(fields["HEIGHT"], ["1"])


class PreprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.glb = cls.root / "source.glb"
        mesh = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5]],
            faces=[[0, 1, 2]],
            process=False,
        )
        write_glb(cls.glb, [(mesh, None)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _dataset(self, name):
        root = Path(tempfile.mkdtemp(dir=self.root))
        scene = root / "InteriorGS" / name
        output = write_scene_tree(scene, self.glb)
        return root, scene, output

    def _input_only_dataset(self, name):
        """预建后续阶段产物，让阶段 1 成为唯一实际执行的步骤。"""
        root = Path(tempfile.mkdtemp(dir=self.root))
        scene = root / "InteriorGS" / name
        output = scene / "output"
        output.mkdir(parents=True)
        (output / "3dgs_denoised.ply").write_bytes(b"ply\n")
        shutil.copyfile(self.glb, output / "3dgs.collision.glb")
        (output / "mesh_surface.pcd").write_bytes(b"pcd\n")
        return root, scene, output

    def _run_preprocess(self, datasets_dir, scene_name, extra_env=None):
        config_path = Path(datasets_dir) / "collection.yaml"
        config_path.write_text(textwrap.dedent(f"""
            profile: zero-foundry-collection
            container: {{name: zero-foundry, visualization_mode: "off", image: zero-foundry:scene2data-legacy, renderer_image: robokit:latest}}
            paths: {{datasets_dir: "{datasets_dir}", data_output_dir: ""}}
            dataset: {{name: InteriorGS, target_scene: "", target_type: point}}
            preprocess:
              denoise: {{max_size: 3.0, min_opacity: 0.1, sor_neighbors: 20, sor_std_ratio: 2.0}}
            collection: {{max_scenes: 10, lidar_render_enabled: true}}
            task: {{groups: 10, targets: 5}}
        """), encoding="utf-8")
        env = os.environ.copy()
        env["DATASETS_DIR"] = "/tmp/should-be-ignored"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(PREPROCESS), "--config", str(config_path), "--scene", scene_name],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )

    def test_preprocess_generates_only_mesh_surface_pcd(self):
        datasets, scene, output = self._dataset("scene_fixed")
        old_pcd = output / "3dgs.pcd"
        old_pcd.write_bytes(b"old-pcd")

        result = self._run_preprocess(datasets, "scene_fixed")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        final_pcd = output / "mesh_surface.pcd"
        self.assertTrue(final_pcd.is_file())
        self.assertGreater(final_pcd.stat().st_size, 0)
        self.assertEqual(old_pcd.read_bytes(), b"old-pcd")
        meta = json.loads(final_pcd.with_suffix(".meta.json").read_text())
        self.assertEqual(meta["frame"], "splat-transform")
        self.assertFalse((output / "3dgs.occ").exists())
        self.assertFalse((output / "3dgs_inflated.occ").exists())

        # 已有最终 PCD 时重复运行不重写
        first_mtime = final_pcd.stat().st_mtime_ns
        second = self._run_preprocess(datasets, "scene_fixed")
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual(final_pcd.stat().st_mtime_ns, first_mtime)

    def test_preprocess_rebuilds_missing_glb_even_when_final_pcd_exists(self):
        datasets, scene, output = self._dataset("scene_existing_final")
        shutil.copyfile(self.glb, output / "mesh_surface.pcd")
        (output / "mesh_surface.meta.json").write_text("{}\n")
        (output / "3dgs.collision.glb").unlink()

        stub_bin = Path(tempfile.mkdtemp(dir=self.root))
        call_log = stub_bin / "docker.log"
        write_fake_docker(stub_bin, self.glb, call_log)
        result = self._run_preprocess(
            datasets, "scene_existing_final", {"PATH": f"{stub_bin}:{os.environ['PATH']}"}
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((output / "3dgs.collision.glb").is_file())
        self.assertTrue(call_log.exists(), "final PCD must not excuse a missing GLB")

    def test_preprocess_rebuilds_missing_collision_mesh(self):
        datasets, scene, output = self._dataset("scene_missing_glb")
        (output / "3dgs.collision.glb").unlink()

        stub_bin = Path(tempfile.mkdtemp(dir=self.root))
        call_log = stub_bin / "docker.log"
        write_fake_docker(stub_bin, self.glb, call_log)
        result = self._run_preprocess(
            datasets, "scene_missing_glb", {"PATH": f"{stub_bin}:{os.environ['PATH']}"}
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((output / "3dgs.collision.glb").is_file())
        self.assertTrue((output / "mesh_surface.pcd").is_file())
        self.assertTrue(call_log.exists(), "voxelize should have been invoked")

    def test_preprocess_fails_when_mesh_conversion_fails(self):
        datasets, scene, output = self._dataset("scene_bad_glb")
        (output / "3dgs.collision.glb").write_bytes(b"not a glb")
        stale_meta = output / "mesh_surface.meta.json"
        stale_meta.write_text('{"stale": true}\n')
        result = self._run_preprocess(datasets, "scene_bad_glb")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((output / "mesh_surface.pcd").exists())
        self.assertFalse(stale_meta.exists())

    def test_preprocess_symlinks_plain_ply_with_arbitrary_name(self):
        datasets, scene, output = self._input_only_dataset("scene_plain")
        source = scene / "apple.ply"
        source.write_bytes(PLAIN_PLY)

        result = self._run_preprocess(datasets, "scene_plain")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        retained = scene / "3dgs.ply"
        self.assertTrue(retained.is_symlink())
        self.assertEqual(os.readlink(retained), "apple.ply")
        link = output / "3dgs.ply"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), "../3dgs.ply")
        self.assertEqual(source.read_bytes(), PLAIN_PLY)

    def _write_stub_docker(self):
        stub_bin = Path(tempfile.mkdtemp(dir=self.root))
        call_log = stub_bin / "docker.log"
        script = stub_bin / "docker"
        script.write_text(
            "#!/bin/bash\n"
            'if [ "$1" = "run" ]; then\n'
            f'  printf "%s\\n" "$*" >> "{call_log}"\n'
            '  out=""\n'
            '  prev=""\n'
            '  for arg in "$@"; do\n'
            '    if [ "$prev" = "-v" ]; then\n'
            '      case "$arg" in\n'
            '        *:/workspace) out="${arg%:/workspace}" ;;\n'
            '      esac\n'
            '    fi\n'
            '    prev="$arg"\n'
            '  done\n'
            '  mkdir -p "$out"\n'
            "  printf 'ply\\n' > \"$out/3dgs.ply\"\n"
            "  exit 0\n"
            "fi\n"
            "exit 0\n"
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return stub_bin, call_log

    def test_preprocess_decompresses_compressed_ply_with_arbitrary_name(self):
        datasets, scene, output = self._input_only_dataset("scene_compressed")
        (scene / "apple.ply").write_bytes(COMPRESSED_PLY)

        stub_bin, call_log = self._write_stub_docker()

        result = self._run_preprocess(
            datasets, "scene_compressed", {"PATH": f"{stub_bin}:{os.environ['PATH']}"}
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        retained = scene / "3dgs.ply"
        self.assertTrue(retained.is_file())
        self.assertFalse(retained.is_symlink())
        self.assertEqual(retained.read_bytes(), b"ply\n")
        link = output / "3dgs.ply"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), "../3dgs.ply")
        log = call_log.read_text()
        self.assertIn("/workspace/apple.ply", log)
        self.assertIn("/workspace/3dgs.ply", log)
        self.assertNotIn("/workspace/output/3dgs.ply", log)

    def test_preprocess_prefers_retained_ply_over_compressed(self):
        datasets, scene, output = self._input_only_dataset("scene_retained")
        (scene / "3dgs_compressed.ply").write_bytes(COMPRESSED_PLY)
        (scene / "3dgs.ply").write_bytes(PLAIN_PLY)

        stub_bin, call_log = self._write_stub_docker()
        result = self._run_preprocess(
            datasets, "scene_retained",
            {"PATH": f"{stub_bin}:{os.environ['PATH']}"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((scene / "3dgs.ply").read_bytes(), PLAIN_PLY)
        self.assertFalse(call_log.exists())
        self.assertEqual(os.readlink(output / "3dgs.ply"), "../3dgs.ply")

    def test_preprocess_rejects_retained_ply_outside_scene_dir(self):
        datasets, scene, output = self._input_only_dataset("scene_retained_outside")
        outside = self.root / "outside-retained.ply"
        outside.write_bytes(PLAIN_PLY)
        (scene / "3dgs.ply").symlink_to(outside)

        result = self._run_preprocess(datasets, "scene_retained_outside")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("场景目录", result.stdout + result.stderr)
        self.assertFalse((output / "3dgs.ply").exists())

    def test_preprocess_replaces_broken_output_symlink_for_compressed_input(self):
        datasets, scene, output = self._input_only_dataset("scene_compressed_broken")
        (scene / "apple.ply").write_bytes(COMPRESSED_PLY)
        (output / "3dgs.ply").symlink_to("../old.ply")

        stub_bin, call_log = self._write_stub_docker()
        result = self._run_preprocess(
            datasets,
            "scene_compressed_broken",
            {"PATH": f"{stub_bin}:{os.environ['PATH']}"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        retained = scene / "3dgs.ply"
        self.assertTrue(retained.is_file())
        self.assertFalse(retained.is_symlink())
        self.assertEqual(retained.read_bytes(), b"ply\n")
        link = output / "3dgs.ply"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), "../3dgs.ply")
        self.assertFalse((scene / "old.ply").exists())
        self.assertEqual(
            sorted(p.name for p in scene.glob("*.ply")),
            ["3dgs.ply", "apple.ply"],
        )
        self.assertIn("/workspace/apple.ply", call_log.read_text())

    def test_preprocess_rejects_multiple_scene_ply_files(self):
        datasets, scene, output = self._input_only_dataset("scene_ambiguous")
        (scene / "apple.ply").write_bytes(PLAIN_PLY)
        (scene / "banana.ply").write_bytes(PLAIN_PLY)

        result = self._run_preprocess(datasets, "scene_ambiguous")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("请只保留一个 3DGS 的 .ply 文件", result.stdout + result.stderr)
        self.assertFalse((output / "3dgs.ply").exists())

    def test_preprocess_rejects_input_ply_outside_scene_dir(self):
        datasets, scene, output = self._input_only_dataset("scene_outside")
        outside = self.root / "outside.ply"
        outside.write_bytes(PLAIN_PLY)
        (scene / "apple.ply").symlink_to(outside)

        result = self._run_preprocess(datasets, "scene_outside")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("场景目录", result.stdout + result.stderr)
        self.assertFalse((output / "3dgs.ply").exists())

    def test_preprocess_replaces_broken_output_symlink(self):
        datasets, scene, output = self._input_only_dataset("scene_broken_link")
        (scene / "apple.ply").write_bytes(PLAIN_PLY)
        (output / "3dgs.ply").symlink_to("../missing.ply")

        result = self._run_preprocess(datasets, "scene_broken_link")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(os.readlink(scene / "3dgs.ply"), "apple.ply")
        self.assertEqual(os.readlink(output / "3dgs.ply"), "../3dgs.ply")


if __name__ == "__main__":
    unittest.main()
