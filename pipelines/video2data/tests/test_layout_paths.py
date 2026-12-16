"""Guard against stale module and file paths in code and entry points."""
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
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


def test_core_web_entrypoints_importable():
    import importlib
    importlib.import_module("video2data.core.web.backend.dataset_review")
    importlib.import_module("video2data.core.web.backend.server")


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


def test_segments_operator_lives_with_stage_implementations():
    from video2data.shared.tasks.registry import REGISTRY

    assert REGISTRY.get("segments").target == (
        "video2data.core.stages.export.segmentation:segmentation"
    )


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
    from video2data.shared.tasks.registry import REGISTRY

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

    from video2data.shared.tasks.registry import REGISTRY

    for operator in REGISTRY.describe():
        module, _, attr = operator["target"].partition(":")
        if not module:
            continue
        getattr(importlib.import_module(module), attr)


def test_top_level_layout_is_main_flow_only():
    allowed = {"core", "shared", "scripts", "docs", "tests"}
    allowed_files = {"__init__.py", "README.md", "requirements.txt"}
    root = Path(__file__).resolve().parents[1]
    entries = {path.name for path in root.iterdir()
               if not path.name.startswith((".", "__")) and path.name != "logs"}
    assert entries - allowed - allowed_files == set()
    assert allowed <= {path.name for path in root.iterdir() if path.is_dir()}
    assert not (root / "web").exists()
    assert not (root / "docs/handbook").exists()


def test_caption_physical_screening_branch_is_removed_with_the_generation_flow():
    import json

    source = (ROOT / "shared/tasks/annotation/vlm_caption/__init__.py").read_text(
        encoding="utf-8")
    assert "physical_screening" not in source
    schema = json.loads(
        (ROOT / "shared/schemas/run_config.schema.json").read_text(encoding="utf-8"))
    assert "physical_screening" not in schema["$defs"]["modelService"]["properties"]


def test_core_cli_has_no_rescreen_action():
    source = (ROOT / "core/__main__.py").read_text(encoding="utf-8")
    assert "rescreen" not in source


def test_current_docs_reference_existing_entrypoints():
    repo = ROOT.parents[1]
    docs = [
        repo / "README.md",
        ROOT / "README.md",
        ROOT / "scripts/README.md",
        ROOT / "docs/read_code.md",
        ROOT / "docs/dataset_file_management.md",
        ROOT / "docs/internal_report_validation.md",
        ROOT / "docs/sampling_policy.md",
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
            ROOT / "README.md", ROOT / "scripts/README.md",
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
