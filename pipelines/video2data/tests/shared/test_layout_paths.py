"""Guard against stale module and file paths in code and entry points."""
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
EXCLUDED = {Path(__file__).resolve()}
EXTENSIONS = {".py", ".sh", ".html", ".service", ".cjs", ".js"}
FORBIDDEN = (
    "video2data.video_curation",
    "video_curation/",
    "video2data.workflows.web_video_to_dataset",
    "workflows/web_video_to_dataset/",
    "video2data.managed_publication",
    "video2data.tasks.alignment.camera_pose_estimate",
    "tasks/alignment/camera_pose_estimate/",
    "video2data.tasks.conversion.dataset_export",
    "tasks/conversion/dataset_export/",
    "video2data.tasks.processing.filter.media_quality_filter",
    "tasks/processing/filter/media_quality_filter/",
    "video2data.tasks.processing.prepare_analysis",
    "tasks/processing/prepare_analysis/",
    "video2data.common.data_io",
    "common/data_io/",
    "video2data.common.logger",
    "common/logger.py",
    "video2data.tasks.segmentation",
    "tasks/segmentation/",
    "video2data.tasks.evaluation.dataset_statistics.managed_reports",
    "tasks/evaluation/dataset_statistics/managed_reports.py",
    "video2data.tasks.evaluation.dataset_statistics.source_reports",
    "tasks/evaluation/dataset_statistics/source_reports.py",
    "video2data.tasks.evaluation.dataset_statistics.report_common",
    "tasks/evaluation/dataset_statistics/report_common.py",
    "video2data.tasks.evaluation.manifest_validate.video",
    "tasks/evaluation/manifest_validate/video.py",
    "video2data.tasks.evaluation.manifest_validate.sequence_bundle",
    "tasks/evaluation/manifest_validate/sequence_bundle.py",
    "video2data.multisource",
    "multisource/",
    "caption_multisource",
    "video2data.nav_generation",
    "nav_generation/",
    "video2data.workflows.generated_video_to_review",
    "workflows/generated_video_to_review/",
    "video2data.workflows.screening",
    "workflows/screening/",
    "video2data.tasks.processing.filter",
    "tasks/processing/filter/",
    "video2data.cli",
    "video2data/config.py",
    "video2data.workflows",
    "workflows/",
    "video2data.framework",
    "video2data.core.framework",
    "core/framework/",
    "video2data.publication",
    "video2data.review_server",
    "video2data.configs",
    "video2data.deploy",
    "handbook/",
    "tutorial_assets/",
    "pipelines/video2data/configs/",
    "pipelines/video2data/schemas/",
    "pipelines/video2data/common/",
    "pipelines/video2data/deploy/",
    "pipelines/video2data/tasks/",
    "pipelines/video2data/framework/",
    "pipelines/video2data/publication.py",
    "pipelines/video2data/review_server.py",
    "from video2data.config import",
    "video2data.web",
    "video2data/web/",
    "review_server",
    "drone-lineage-review.service",
    "check_marquez.cjs",
    "check_review.cjs",
    "video2data.shared.tasks",
    "video2data.shared.inference",
    "video2data.shared.parallel",
    "video2data.shared.base.base_task",
    "video2data.shared.base.base_workflow",
    "video2data.shared.io.data_loader",
    "video2data.shared.io.data_saver",
    "video2data.shared.io.layout",
    "video2data.core.publication",
    "video2data.core.stages.export",
    "core/stages/export/",
    "core/publication.py",
    "shared/tasks/",
    "shared/inference/",
    "shared/parallel/",
    "base_workflow",
    "base_task",
    "data_loader",
    "data_saver",
    "scripts/feedback",
    "feedback_review",
    "presentation.py",
    "recipes.py",
    "timing.html",
    "intermediates.html",
    "results.html",
    "video2data.core.web.backend.dataset_review",
    "video2data.core.review",
    "dataset_review.py",
    "dataset_index.html",
    "dataset_review.html",
    "dataset_review.js",
    "dataset_review.css",
    "dataset_index.js",
    "managed_review_browser",
    "core/export/dataset_overview.py",
    "core/export/clip_policy.py",
    "core/stage_labels.py",
    "manual_preview.py",
    "backend/resources.py",
    "serve_dataset.py",
    "decisions.jsonl",
    "video2data.core.workflow",
    "video2data.core.manual",
    "video2data.core.dataset_bundle",
    "video2data.core.run_state",
    "video2data.scripts.pipeline",
    "core/workflow.py",
    "core/manual.py",
    "core/dataset_bundle.py",
    "core/run_state.py",
    "scripts/pipeline",
)


def test_no_stale_module_paths_in_code_and_entrypoints():
    offenders = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in EXTENSIONS:
            continue
        if "__pycache__" in path.parts or path.resolve() in EXCLUDED:
            continue
        relative = path.relative_to(ROOT)
        if relative.parts[0] == "tests":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for needle in FORBIDDEN:
            if needle in text:
                offenders.append(f"{path.relative_to(ROOT)}: {needle}")
    assert not offenders, "\n".join(offenders)


def test_core_entrypoints_importable():
    import importlib
    importlib.import_module("video2data.core.export.review_page")
    importlib.import_module("video2data.core.export.lineage")


def test_removed_compat_shims_are_not_importable():
    import importlib.util

    for name in (
        "video2data.common.data_io",
        "video2data.common.data_io.layout",
        "video2data.common.logger",
    ):
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            spec = None
        assert spec is None


def test_registry_lists_only_current_core_operations():
    from video2data.core.stages.registry import REGISTRY

    assert {row["name"] for row in REGISTRY.describe()} == {
        "register", "quality", "analysis", "vipe",
        "sequence_export", "verify",
    }


def test_multisource_branch_removed():
    import importlib.util

    try:
        spec = importlib.util.find_spec("video2data.multisource")
    except ModuleNotFoundError:
        spec = None
    assert spec is None


def test_generation_branches_removed():
    import importlib.util

    for name in ("video2data.nav_generation",
                 "video2data.workflows.generated_video_to_review"):
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            spec = None
        assert spec is None


def test_screening_branch_removed():
    import importlib.util

    try:
        spec = importlib.util.find_spec("video2data.workflows.screening")
    except ModuleNotFoundError:
        spec = None
    assert spec is None


def test_screening_operators_removed():
    from video2data.core.stages.registry import REGISTRY

    for name in ("visual_criteria", "visual_criteria_evaluate",
                 "prompt_video_evidence", "prompt_video_parse",
                 "prompt_video_summary"):
        with pytest.raises(ValueError):
            REGISTRY.get(name)


def test_mine_ros_branch_removed():
    import importlib.util

    for name in ("video2data.cli", "video2data.config",
                 "video2data.workflows.mine_rosbag_to_dataset",
                 "video2data.web", "video2data.core.web.review_server"):
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            spec = None
        assert spec is None
    for name in ("drone-lineage-review.service", "check_marquez.cjs",
                 "check_review.cjs"):
        assert not (ROOT / "scripts/deploy" / name).exists()


def test_registry_targets_import():
    import importlib

    from video2data.core.stages.registry import REGISTRY

    for operator in REGISTRY.describe():
        module, _, attr = operator["target"].partition(":")
        if not module:
            continue
        getattr(importlib.import_module(module), attr)


def test_top_level_layout_is_main_flow_only():
    allowed = {"core", "shared", "scripts", "docs", "tests"}
    allowed_files = {"__init__.py", "README.md", "requirements.txt"}
    root = Path(__file__).resolve().parents[2]
    entries = {path.name for path in root.iterdir()
               if not path.name.startswith((".", "__")) and path.name != "logs"}
    assert entries - allowed - allowed_files == set()
    assert allowed <= {path.name for path in root.iterdir() if path.is_dir()}
    assert not (root / "web").exists()
    assert not (root / "docs/handbook").exists()


def test_source_layout_uses_domain_packages():
    for relative in (
        "core/pipeline/__init__.py",
        "core/pipeline/workflow.py",
        "core/pipeline/manual.py",
        "core/pipeline/dataset_bundle.py",
        "core/pipeline/run_state.py",
        "scripts/entrypoints/run_stage.sh",
        "tests/core/pipeline/__init__.py",
        "tests/core/stages/__init__.py",
        "tests/core/export/__init__.py",
        "tests/core/profiles/__init__.py",
        "tests/shared/__init__.py",
        "tests/scripts/__init__.py",
        "tests/browser/review_page_browser.cjs",
    ):
        assert (ROOT / relative).is_file(), relative
    for relative in (
        "core/workflow.py",
        "core/manual.py",
        "core/dataset_bundle.py",
        "core/run_state.py",
        "scripts/pipeline",
        "tests/test_managed_pipeline.py",
        "tests/review_page_browser.cjs",
    ):
        assert not (ROOT / relative).exists(), relative


def test_caption_annotation_branch_is_removed():
    import json

    assert not (ROOT / "shared/tasks").exists()
    schema = json.loads(
        (ROOT / "shared/schemas/run_config.schema.json").read_text(encoding="utf-8"))
    assert "modelService" not in schema["$defs"]
    assert "tasks" not in schema["properties"]


def test_current_run_web_viewer_removed():
    assert not (ROOT / "core/web").exists()
    assert not (ROOT / "scripts/review").exists()
    assert not (ROOT / "scripts/deploy/marquez-evidence-view.js").exists()


def test_core_cli_has_no_rescreen_action():
    source = (ROOT / "core/__main__.py").read_text(encoding="utf-8")
    assert "rescreen" not in source


def test_current_docs_reference_existing_entrypoints():
    repo = ROOT.parents[1]
    docs = [
        repo / "README.md",
        ROOT / "README.md",
        ROOT / "docs/read_code.md",
        ROOT / "docs/dataset_file_management.md",
    ]
    forbidden = (
        "run_batch.sh", "summarize_batch.sh", "serve_collection.sh",
        "serve_dataset.sh", "CAPTION_BATCH.md", "video2data/tasks/registry.py",
        "video2data.web", "review_server",
    )
    offenders = []
    for path in docs:
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            if needle in text:
                offenders.append(f"{path}: {needle}")
    assert not offenders, "\n".join(offenders)


def test_docs_do_not_point_at_pre_consolidation_paths():
    repo = ROOT.parents[1]
    docs = [repo / "README.md", *sorted((repo / "docs").rglob("*.md")),
            ROOT / "README.md",
            *sorted((ROOT / "docs").rglob("*.md"))]
    forbidden = (
        "pipelines/video2data/configs/",
        "pipelines/video2data/schemas/",
        "pipelines/video2data/common/",
        "pipelines/video2data/deploy/",
        "pipelines/video2data/tasks/",
        "pipelines/video2data/framework/",
        "pipelines/video2data/publication.py",
        "pipelines/video2data/review_server.py",
        "pipelines/video2data/web/",
        "video2data.web",
        "review_server",
        "core/workflow.py",
        "core/manual.py",
        "core/dataset_bundle.py",
        "core/run_state.py",
        "tests.test_run_config",
    )
    offenders = []
    for path in docs:
        if "superpowers" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            if needle in text:
                offenders.append(f"{path}: {needle}")
    assert not offenders, "\n".join(offenders)


def test_current_schema_and_objects_note_are_in_place():
    from video2data.shared.configs.run_config import SCHEMA_PATH
    from video2data.shared.contracts.sequence_bundle import SCHEMA_DIRECTORY

    assert SCHEMA_DIRECTORY == ROOT / "shared/schemas"
    assert SCHEMA_PATH == SCHEMA_DIRECTORY / "run_config.schema.json"
    for name in ("asset_manifest.schema.json", "sequence_bundle.schema.json",
                 "sequence_index.schema.json", "run_config.schema.json"):
        assert (SCHEMA_DIRECTORY / name).is_file()
    objects = (ROOT / "shared/storage/objects.py").read_text(encoding="utf-8")
    assert "尚未接入" in objects and "主链" in objects


def test_current_docs_links_exist():
    repo = ROOT.parents[1]
    docs = [
        repo / "README.md", repo / "docs/pipeline.md",
        repo / "docs/distributed.md", repo / "docs/todo.md",
        ROOT / "README.md",
    ]
    docs += [ROOT / "docs" / name for name in (
        "current_code_framework.md", "read_code.md", "manual_stages.md",
        "dataset_file_management.md", "timing.md",
        "readable_lineage.md", "validation.md")]
    import re
    missing = []
    for path in docs:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"\]\(([^)]+)\)", text):
            target = match.group(1)
            if target.startswith(("http://", "https://", "#")) or "<" in target:
                continue
            target = target.split("#")[0]
            if target and not (path.parent / target).resolve().exists():
                missing.append(f"{path}: {target}")
    assert not missing, "\n".join(missing)
