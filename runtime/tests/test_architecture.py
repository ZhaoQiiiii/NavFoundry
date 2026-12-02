import copy
import json

from drone_pipeline.framework.architecture import architecture, check_architecture, code_tree, read_spec
from drone_pipeline.tasks.registry import REGISTRY


def test_current_architecture_matches_real_modules_and_executable_order():
    result = architecture()
    assert result["verification"]["passed"], result["verification"]["errors"]
    assert len(result["categories"]) == 7
    assert "scene_clip/  【规划】" in code_tree()


def test_rejects_operator_returning_to_monolithic_compatibility_module():
    operators = copy.deepcopy(REGISTRY.describe())
    operators[0]["target"] = "drone_pipeline.video_curation.workflow:register"
    result = check_architecture(operators=operators)
    assert "operator_outside_responsibility:register" in result["errors"]


def test_planned_paths_do_not_count_as_implementations():
    spec = read_spec()
    event = next(m for m in spec["modules"] if m["id"] == "segmentation")["children"][-1]
    event["state"] = "implemented"
    assert "missing_implementation_path:" + event["path"] in check_architecture(spec)["errors"]


def test_document_order_and_path_traversal_are_rejected():
    spec = read_spec()
    spec["video_order"].reverse()
    spec["modules"][0]["children"][0]["path"] = "../outside"
    result = check_architecture(spec)
    assert "documented_video_order_differs_from_registry" in result["errors"]
    assert "unsafe_architecture_path:../outside" in result["errors"]


def test_changed_executable_sequence_is_detected(tmp_path):
    # Minimal isolated source tree; assert the order diagnostic independently
    # of intentionally absent implementation paths.
    path = tmp_path / "drone_pipeline/workflows/web_video_to_dataset/workflow.py"
    path.parent.mkdir(parents=True)
    path.write_text("steps = [('segments', None), ('qwen', None)]")
    assert "executable_workflow_order_changed" in check_architecture(root=tmp_path, operators=[])["errors"]


def test_web_paths_resolve_from_repository_root():
    spec = read_spec()
    web_paths = [n["path"] for m in spec["modules"] for n in [m, *m["children"]]
                 if n["path"].startswith("web/")]
    assert web_paths
    errors = check_architecture(spec)["errors"]
    assert not [e for e in errors if any(p in e for p in web_paths)]


def test_only_explicit_repository_roots_resolve_from_parent():
    spec = read_spec()
    node = next(n for m in spec["modules"] for n in [m, *m["children"]]
                if n["path"].startswith("web/"))
    node["path"] = "other" + node["path"][3:]
    assert "missing_implementation_path:" + node["path"] in check_architecture(spec)["errors"]


def test_cli_architecture_needs_neither_profile_nor_gpu(capsys):
    from drone_pipeline.framework.__main__ import main
    assert main(["architecture"]) == 0
    assert json.loads(capsys.readouterr().out)["verification"]["passed"]


def test_analysis_copy_separates_ranges_from_clip_export():
    from web.backend.resources import page_path
    for page in ('manual.html', 'architecture.html'):
        text = page_path(page).read_text()
        assert '镜头检测与分析范围划分' in text
        assert '不导出切片' in text
        assert '事件切分还没做' in text
        assert '分析窗口索引' not in text
    processing = next(m for m in read_spec()['modules'] if m['id'] == 'processing')
    assert '不导出切片' in processing['outputs']
