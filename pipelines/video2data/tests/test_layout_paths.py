"""Guard against stale module and file paths in code and entry points."""
from pathlib import Path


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


def test_review_server_entrypoint_importable():
    import importlib
    importlib.import_module("video2data.review_server")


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
    from video2data.tasks.registry import REGISTRY

    assert REGISTRY.get("segments").target == (
        "video2data.core.stages.export.segmentation:segmentation"
    )
