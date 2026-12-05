"""端到端薄编排：现有清洗/发布 → WAM/VLA 派生 → 标准候选包导出。

只调用已有入口，不改变审核与训练准入语义。任何必要阶段失败、blocked 或
annotate.ok=false 都不输出声明 complete 的候选包；导出目录与处理 root 分离。
"""
from pathlib import Path

from common.storage.local import read_json
from drone_pipeline.tasks.conversion.dataset_export.candidate_bundle import (
    export_candidate_bundle,
)
from drone_pipeline.tasks.conversion.dataset_export.wam_dataset import build_wam_dataset
from drone_pipeline.workflows.web_video_to_dataset.workflow import Workflow


def required_stages_complete(verification):
    if not isinstance(verification, dict):
        return False
    if verification.get("cpu_processing_passed") is not True:
        return False
    if verification.get("blocked_stages"):
        return False
    if not (verification.get("model_verification") or {}).get("passed"):
        return False
    return True


def prepare_video_dataset_bundle(runtime_config, derivation_config, output_root):
    """运行必要阶段并导出本次运行产生的候选包；失败时不打包旧结果。"""
    processing_root = Path(runtime_config["root"]).resolve()
    candidate_root = Path(output_root).resolve()
    if (candidate_root == processing_root
            or candidate_root.is_relative_to(processing_root)
            or processing_root.is_relative_to(candidate_root)):
        raise ValueError("candidate_output_overlaps_processing_root")
    workflow = Workflow(runtime_config)
    try:
        verification = workflow.execute()
    except Exception as error:
        raise ValueError("workflow_execution_failed: " + type(error).__name__) from None
    if not required_stages_complete(verification):
        raise ValueError("workflow_required_stages_incomplete")
    publication_path = workflow.run / "publication.json"
    if not publication_path.is_file():
        raise ValueError("workflow_publication_missing")
    publication = read_json(publication_path)
    review_dir = Path(publication["published_path"])
    if not review_dir.is_dir():
        raise ValueError("workflow_publication_missing")
    build = build_wam_dataset(review_dir, dict(derivation_config, action="build"),
                              processing_root)
    if build.get("ok") is not True:
        raise ValueError("derivation_build_failed")
    derivation_id, derived_dir = build["derivation_id"], build["derived_dir"]
    model = (derivation_config.get("annotation") or {}).get("model")
    if isinstance(model, dict):
        annotate = build_wam_dataset(
            review_dir, dict(derivation_config, action="annotate",
                             derivation_id=derivation_id), processing_root)
        if annotate.get("ok") is not True:
            raise ValueError("derivation_annotation_failed")
        derivation_id, derived_dir = annotate["derivation_id"], annotate["derived_dir"]
    exported = export_candidate_bundle(review_dir, Path(derived_dir), output_root)
    return {"ok": True, "run_id": workflow.id,
            "dataset_version": publication["dataset_version"],
            "derivation_id": derivation_id,
            "candidate_bundle_dir": exported["bundle_dir"],
            "bundle_id": exported["bundle_id"],
            "training_release_created": False,
            "counts": exported["counts"], "missing": exported["missing"]}
