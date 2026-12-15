import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_manager"))

from preview_builder import (  # noqa: E402
    SCHEMA,
    build_manifest,
    main,
    render_html,
    write_preview,
)

TEMPLATE = ROOT / "tools" / "data_manager" / "preview_template.html"


def write_record(sample_dir, *, status="ok", frames=2, rgb_frames=0,
                 group_id=None, target_index=None, sequence_id=None):
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    group_id = group_id if group_id is not None else sample_dir.parent.name
    target_index = (target_index if target_index is not None
                    else int(sample_dir.name))
    record = {
        "schema": "zero-foundry/sample-v1",
        "status": status,
        "dataset": "InteriorGS",
        "scene": "scene_a",
        "group_id": group_id,
        "target_index": target_index,
        "target_type": "point",
        "v_cmd_mps": 3.0,
        "config": {"path": "/tmp/config.yaml", "sha256": "abc"},
        "renderer": "gsplat",
        "simulator": "perfect_drone",
        "created_at_ns": 1,
        "frames": frames,
        "rgb_frames": rgb_frames,
        "depth_frames": frames,
        "record_color": 0 if rgb_frames == 0 else 1,
        "record_depth": 1,
        "exit_code": 0 if status == "ok" else 2,
    }
    if sequence_id is not None:
        record["sequence_id"] = sequence_id
    (sample_dir / "record.json").write_text(
        json.dumps(record), encoding="utf-8")


def write_states(scene_dir, collections):
    (scene_dir / "states.json").write_text(json.dumps({
        "schema": "zero-foundry/scene-state-v1",
        "collections": collections,
    }), encoding="utf-8")


class PreviewManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "ZeroWAM" / "InteriorGS"
        self.dataset.mkdir(parents=True)

    def test_flat_and_grouped_paths_are_used_directly(self):
        write_record(self.dataset / "scene_a" / "group_001_target_001",
                     group_id="1", target_index=1,
                     sequence_id="group_001_target_001")
        write_record(self.dataset / "scene_a" / "1" / "2")
        manifest = build_manifest(self.dataset)
        samples = manifest["scenes"][0]["samples"]
        self.assertEqual(
            [sample["path"] for sample in samples],
            ["group_001_target_001", "1/2"])
        self.assertEqual(
            [sample["group_id"] for sample in samples], ["1", "1"])

    def test_same_sequence_name_in_two_scenes_stays_separate(self):
        for scene in ("scene_a", "scene_b"):
            write_record(self.dataset / scene / "group_001_target_001",
                         group_id="1", target_index=1,
                         sequence_id="group_001_target_001")
        manifest = build_manifest(self.dataset)
        self.assertEqual(
            [scene["name"] for scene in manifest["scenes"]],
            ["scene_a", "scene_b"])
        for scene in manifest["scenes"]:
            self.assertEqual(len(scene["samples"]), 1)
            self.assertEqual(scene["samples"][0]["path"],
                             "group_001_target_001")

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_manifest_orders_scenes_and_samples(self):
        write_record(self.dataset / "scene_b" / "2" / "1")
        write_record(self.dataset / "scene_b" / "1" / "10")
        write_record(self.dataset / "scene_b" / "1" / "2")
        write_record(self.dataset / "scene_a" / "1" / "1")

        manifest = build_manifest(self.dataset)

        self.assertEqual(manifest["schema"], SCHEMA)
        self.assertEqual(manifest["dataset"], "InteriorGS")
        self.assertEqual(
            [scene["name"] for scene in manifest["scenes"]],
            ["scene_a", "scene_b"],
        )
        self.assertEqual(
            [sample["path"] for sample in manifest["scenes"][1]["samples"]],
            ["1/2", "1/10", "2/1"],
        )

    def test_scene_status_and_failed_targets_come_from_states_json(self):
        scene = self.dataset / "scene_a"
        write_record(scene / "1" / "1", status="ok")
        write_record(scene / "1" / "2", status="failed")
        failed = [{
            "target": {"x": 1.0, "y": 2.0, "z": 0.5},
            "reason": "goal_no_motion",
            "distance": 2.5,
        }]
        write_states(scene, {
            "point": {
                "status": "partial",
                "exit_code": 1,
                "failed_targets": failed,
            }
        })

        entry = build_manifest(self.dataset)["scenes"][0]

        self.assertEqual(entry["status"], "partial")
        self.assertEqual(entry["collections"]["point"]["exit_code"], 1)
        self.assertEqual(entry["collections"]["point"]["failed_targets"], failed)

    def test_missing_states_and_records_fall_back_without_crashing(self):
        empty = self.dataset / "scene_empty"
        empty.mkdir()
        write_record(self.dataset / "scene_ok" / "1" / "1", status="ok")
        write_record(self.dataset / "scene_bad" / "1" / "1", status="failed")
        write_record(self.dataset / "scene_partial" / "1" / "1", status="ok")
        write_record(self.dataset / "scene_partial" / "1" / "2", status="failed")

        scenes = {scene["name"]: scene for scene in
                  build_manifest(self.dataset)["scenes"]}

        self.assertEqual(scenes["scene_empty"]["status"], "empty")
        self.assertEqual(scenes["scene_empty"]["samples"], [])
        self.assertEqual(scenes["scene_ok"]["status"], "finished")
        self.assertEqual(scenes["scene_bad"]["status"], "failed")
        self.assertEqual(scenes["scene_partial"]["status"], "partial")
        self.assertEqual(scenes["scene_ok"]["collections"], {})

    def test_sample_entry_includes_exit_code(self):
        write_record(self.dataset / "scene_a" / "1" / "1", status="ok", frames=3)

        sample = build_manifest(self.dataset)["scenes"][0]["samples"][0]

        self.assertEqual(sample["exit_code"], 0)
        self.assertEqual(sample["depth_frames"], 3)

    def test_has_rgb_reads_record_and_file(self):
        scene = self.dataset / "scene_a"
        write_record(scene / "1" / "1", rgb_frames=2)
        write_record(scene / "1" / "2", rgb_frames=0)
        (scene / "1" / "2" / "rgb.npy").write_bytes(b"rgb")
        write_record(scene / "1" / "3", rgb_frames=0)

        samples = {
            sample["path"]: sample
            for sample in build_manifest(self.dataset)["scenes"][0]["samples"]
        }

        self.assertTrue(samples["1/1"]["has_rgb"])
        self.assertTrue(samples["1/2"]["has_rgb"])
        self.assertFalse(samples["1/3"]["has_rgb"])
        self.assertEqual(samples["1/1"]["rgb_frames"], 2)

    def test_3dgs_prefers_scene_root_then_output(self):
        source = self.root / "InteriorGS"
        for name in ("scene_root", "scene_output", "scene_none"):
            write_record(self.dataset / name / "1" / "1")
        (source / "scene_root").mkdir(parents=True)
        (source / "scene_root" / "3dgs.ply").write_bytes(b"ply")
        (source / "scene_output" / "output").mkdir(parents=True)
        (source / "scene_output" / "output" / "3dgs.ply").write_bytes(b"ply")
        (source / "scene_none").mkdir(parents=True)

        scenes = {scene["name"]: scene for scene in
                  build_manifest(self.dataset, source)["scenes"]}

        self.assertEqual(
            scenes["scene_root"]["3dgs"],
            os.path.relpath(source / "scene_root" / "3dgs.ply", self.dataset),
        )
        self.assertEqual(
            scenes["scene_output"]["3dgs"],
            os.path.relpath(
                source / "scene_output" / "output" / "3dgs.ply",
                self.dataset,
            ),
        )
        self.assertIsNone(scenes["scene_none"]["3dgs"])

    def test_manifest_uses_relative_paths_and_ignores_structure_json(self):
        scene = self.dataset / "scene_a"
        write_record(scene / "1" / "1")
        (scene / "structure.json").write_text(
            '{"sentinel": "DO_NOT_EMBED"}', encoding="utf-8")

        manifest = build_manifest(self.dataset)
        serialized = json.dumps(manifest, ensure_ascii=False)

        self.assertNotIn("DO_NOT_EMBED", serialized)
        self.assertNotIn(str(self.dataset), serialized)
        self.assertNotIn(str(self.root), serialized)


class PreviewHtmlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "ZeroWAM" / "InteriorGS"
        scene = self.dataset / "scene_a"
        write_record(scene / "1" / "1", frames=3)
        self.manifest = build_manifest(self.dataset)

    def tearDown(self):
        self.tmp.cleanup()

    def test_render_html_injects_manifest_and_title(self):
        template = TEMPLATE.read_text(encoding="utf-8")
        html = render_html(self.manifest, template, "My Preview")

        self.assertIn("scene_a", html)
        self.assertIn("My Preview", html)
        self.assertNotIn("__MANIFEST__", html)
        self.assertNotIn("__TITLE__", html)

    def test_render_html_escapes_script_closing_tag(self):
        template = TEMPLATE.read_text(encoding="utf-8")
        manifest = json.loads(json.dumps(self.manifest))
        manifest["scenes"][0]["name"] = "</script><script>alert(1)</script>"
        html = render_html(manifest, template, "</script><script>alert(2)</script>")

        self.assertNotIn("</script><script>alert", html)
        self.assertIn("<\\/script>", html)

    def test_write_preview_writes_one_atomic_file(self):
        output = self.root / "out" / "index.html"
        result = write_preview(self.dataset, output)

        self.assertEqual(result, output)
        self.assertTrue(output.is_file())
        self.assertFalse(output.with_name(output.name + ".tmp").exists())
        self.assertIn("未采集彩色图", output.read_text(encoding="utf-8"))

    def test_template_has_required_panels_and_no_structure_json(self):
        text = TEMPLATE.read_text(encoding="utf-8")
        for element_id in (
            "scene-list", "scene-title", "scene-status", "sample-list",
            "color-panel", "color-placeholder", "color-canvas",
            "depth-panel", "depth-canvas", "depth-legend",
            "depth-legend-gradient", "depth-note",
            "trajectory-panel", "trajectory-canvas",
            "load-3dgs",
        ):
            self.assertIn('id="%s"' % element_id, text)
        self.assertIn("未采集彩色图", text)
        self.assertNotIn("structure.json", text)

    def test_template_has_stats_detail_failure_and_shared_playback_containers(self):
        text = TEMPLATE.read_text(encoding="utf-8")
        for element_id in (
            "stat-scenes", "stat-published", "stat-attention", "stat-generated",
            "scene-filters", "sample-filters",
            "sample-detail", "sample-frames", "sample-rgb-frames",
            "sample-depth-frames", "sample-published", "sample-exit-code",
            "scene-failures", "scene-failures-list",
            "playback-toggle", "frame-previous", "frame-next",
            "frame-slider", "frame-counter",
        ):
            self.assertIn('id="%s"' % element_id, text)

    def test_template_exposes_filter_rules_and_stats(self):
        text = TEMPLATE.read_text(encoding="utf-8")
        for token in (
            "function sceneMatchesFilter", "function sampleMatchesFilter",
            "function sampleStatusClass", "ATTENTION_STATUSES",
            "updateDatasetStats", "当前查看项不在筛选结果中",
            "aria-pressed", "data-scene-filter", "data-sample-filter",
        ):
            self.assertIn(token, text)

    def test_template_shows_failures_and_optional_data_fallbacks(self):
        text = TEMPLATE.read_text(encoding="utf-8")
        for token in (
            "scene-failures", "failed_targets", "sample.exit_code",
            "sample.depth_frames", "sample.rgb_frames", "DEPTH_DTYPE",
            "[hidden]", 'new URL(current["3dgs"], window.location.href)',
            "rgb = null", "彩色图不可用", "rgbError", "function stepFrame",
            "depthLegendGradient", "0 为无效值", "depth-legend-labels",
            "onSampleCleared", "onSampleLoadFailed",
        ):
            self.assertIn(token, text)

    def test_template_has_3d_trajectory_and_optional_3dgs(self):
        text = TEMPLATE.read_text(encoding="utf-8")
        self.assertIn("加载 3DGS 场景", text)
        self.assertIn("MAX_3DGS_POINTS", text)
        self.assertIn("OrbitControls", text)
        self.assertIn('["3dgs"]', text)
        self.assertIn("parsePly", text)
        self.assertIn("depthTest: false", text)
        for token in (
            "reset-view", "resetCameraView", "visibleBounds", "trajectoryBounds",
            "轨迹时间方向", "拖动旋转", "滚轮缩放",
        ):
            self.assertIn(token, text)

    def test_template_uses_three_columns_with_sequences_on_the_right(self):
        text = TEMPLATE.read_text(encoding="utf-8")

        self.assertIn("grid-template-columns: 260px minmax(0, 1fr)", text)
        self.assertIn("clamp(300px, 28vw, 420px)", text)
        self.assertIn("min-height: 280px", text)
        self.assertIn(".viewer-grid", text)
        workspace = text.index('<section class="workspace">')
        scene_head = text.index('<div class="scene-head">')
        sample_list = text.index('<div id="sample-list"')
        viewer = text.index('<div class="viewer-grid">')
        trajectory = text.index('<section id="trajectory-panel"')
        rail = text.index('<aside class="sequence-rail">')
        color = text.index('<section id="color-panel"')
        depth = text.index('<section id="depth-panel"')

        self.assertLess(workspace, scene_head)
        self.assertLess(scene_head, sample_list)
        self.assertLess(sample_list, viewer)
        self.assertLess(viewer, trajectory)
        self.assertLess(trajectory, rail)
        self.assertLess(rail, color)
        self.assertLess(color, depth)
        self.assertNotIn('id="scene-3d-panel"', text)

    def test_template_autoloads_scene_and_autoplays_depth(self):
        text = TEMPLATE.read_text(encoding="utf-8")

        self.assertIn("function load3dgsForScene", text)
        self.assertIn("load3dgsForScene(current)", text)
        self.assertIn("selectScene(manifest.scenes[0])", text)
        self.assertIn("function startPlayback", text)
        self.assertIn("startPlayback();", text)
        self.assertIn("timestamps.data[0]", text)
        self.assertIn("gsPoints ? 2.5 : 1", text)
        self.assertIn('id="playback-toggle"', text)

    def test_template_has_npy_npz_and_sample_loading(self):
        text = TEMPLATE.read_text(encoding="utf-8")
        self.assertIn("function parseNpy", text)
        self.assertIn("function parseNpz", text)
        self.assertIn("function loadSample", text)
        self.assertIn("Uint16Array", text)
        self.assertIn("Float64Array", text)
        self.assertIn("sample.has_rgb", text)
        self.assertIn("未采集彩色图", text)

    def test_cli_returns_2_for_missing_dataset(self):
        output = self.root / "index.html"
        result = main([
            "--dataset-dir", str(self.root / "missing"),
            "--output", str(output),
        ])
        self.assertEqual(result, 2)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
