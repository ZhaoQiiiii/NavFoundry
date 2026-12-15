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
    "video2data.tasks.segmentation.sequence_clips",
    "tasks/segmentation/sequence_clips.py",
    "video2data.tasks.segmentation.clip_policy",
    "tasks/segmentation/clip_policy.py",
    "video2data.tasks.segmentation.source_splits",
    "tasks/segmentation/source_splits.py",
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
