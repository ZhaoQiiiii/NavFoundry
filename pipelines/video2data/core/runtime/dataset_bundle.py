"""端到端薄编排：managed profile 运行四阶段主链并导出 sequence 数据集。

调度顺序固定为 execute → snapshot → export → finalize_sequence；导出目录与
处理 root 分离。任何必要阶段失败或验收不完整都不输出声明 complete 的包。
"""
from copy import deepcopy
from pathlib import Path

from video2data.core.shared.io.video import validate_long_edge
from video2data.core.runtime.run_config import validate_sequence_export_policy
from video2data.core.shared.runtime.gpu_devices import DEFAULT_MIN_FREE_MEMORY_MB, validate_vipe_gpu_config
from video2data.core.shared.contracts.prediction_contract import (
    MANAGED_PROFILE,
    validate_artifact_mode_for_profile,
)
from video2data.core.stages.export.sequence_bundle import export_sequence_dataset
from video2data.core.stages.export.snapshot import managed_run_snapshot
from video2data.core.runtime.workflow import Workflow


def apply_managed_vipe_defaults(runtime_config):
    """Return a copy with the managed ViPE scaling and memory defaults applied.

    Accepts either the unified run config (``models.vipe``) or the compiled
    runtime config (``vipe``), so the resolved snapshot and the workflow see
    the same effective default.
    """
    config = deepcopy(runtime_config)
    models = config.get("models")
    section = models if isinstance(models, dict) else config
    vipe = section.get("vipe")
    if not isinstance(vipe, dict):
        vipe = section["vipe"] = {}
    vipe.setdefault("inference_long_edge", 512)
    vipe.setdefault("min_free_memory_mb", DEFAULT_MIN_FREE_MEMORY_MB)
    return config


def validate_managed_preflight(runtime_config):
    """Reject configurations the managed depth/state export cannot honor."""
    strategy = (runtime_config.get("parameters") or {}).get("segmentation_strategy")
    if strategy not in {"scene", "hybrid"}:
        raise ValueError("managed_profile_requires_scene_strategy")
    vipe = runtime_config.get("vipe") or {}
    validate_artifact_mode_for_profile(MANAGED_PROFILE, vipe)
    if not vipe.get("python"):
        raise ValueError("managed_profile_requires_vipe_python")
    validate_vipe_gpu_config(vipe)
    validate_long_edge(vipe.get("inference_long_edge", 0))
    if runtime_config.get("gpu_enabled") is not True:
        raise ValueError("managed_profile_requires_gpu")
    return True


def managed_exit_code(result):
    """0 complete with sequences, 1 processing/empty, 2 contract failure."""
    if not isinstance(result, dict) or result.get("ok") is not True:
        return 2
    if result.get("processing_complete") is not True:
        return 1
    if result.get("sequence_available") is not True:
        return 1
    caption = result.get("caption")
    if isinstance(caption, dict):
        if caption.get("error"):
            return 2
        counts = caption.get("counts")
        if isinstance(counts, dict) and counts.get("failed", 0) > 0:
            return 1
    return 0


def prepare_managed_dataset(runtime_config, export_config, output_root,
                            run_id=None, *, per_video_captioner=None):
    """Run the current workflow and export the managed package from its own receipts."""
    export_config = validate_sequence_export_policy(export_config)
    runtime_config = apply_managed_vipe_defaults(runtime_config)
    vipe = runtime_config["vipe"]
    vipe["inference_long_edge"] = validate_long_edge(vipe["inference_long_edge"])
    validate_managed_preflight(runtime_config)
    processing_root = Path(runtime_config["root"]).resolve()
    output_root = Path(output_root).resolve()
    if (output_root == processing_root
            or output_root.is_relative_to(processing_root)
            or processing_root.is_relative_to(output_root)):
        raise ValueError("managed_output_overlaps_processing_root")
    workflow = Workflow(runtime_config, run_id)
    failure = None
    try:
        if per_video_captioner is None:
            verification = workflow.execute()
        else:
            verification = workflow.execute(
                on_sample_complete=lambda row: (
                    per_video_captioner.on_video_complete(workflow, row)))
    except Exception as error:
        verification = None
        failure = type(error).__name__
    snapshot = managed_run_snapshot(workflow, verification, export_config or {})
    result = export_sequence_dataset(snapshot, output_root, export_config or {})
    if failure:
        result["processing_error"] = failure
    elif result.get("ok") is True:
        final_state = workflow.finalize_sequence(result)
        result["run_id"] = workflow.id
        result["execution"] = final_state["execution"]
    return result
