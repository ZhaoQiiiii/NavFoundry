"""从这里看整条视频线的顺序和算法所在位置。

REGISTRY 是“阶段名 → 实现函数”的地址簿，不复制算法。VIDEO_ORDER 固定为
接入、预处理、对齐、标注、切分、发布。qwen / vipe 是兼容历史记录的阶段键，
并不保证实际模型就是 Qwen / ViPE；实际模型以本次配置和结果中的 model/backend 为准。
availability=not_implemented 的条目只有能力说明，不能当作已执行的算子。
"""
from video2data.common.core import Operator, OperatorRegistry

T = "video2data.tasks."
REGISTRY = OperatorRegistry([
    Operator("register", "acquisition", T+"acquisition.synthetic.model_video_ingest:register"),
    Operator("quality", "processing", T+"processing.filter.media_quality_filter:quality"),
    Operator("duplicates", "processing", T+"processing.clean.video_deduplicate:duplicates"),
    Operator("analysis", "processing", T+"processing.prepare_analysis:prepare_analysis"),
    Operator("source_pose", "alignment", T+"alignment.pose_align:source_pose", limitation="source-specific estimated poses"),
    Operator("vipe", "alignment", T+"alignment.camera_pose_estimate:estimate", "gpu", limitation="legacy stage key; selected backend ViPE/Pi3/Pi3X recorded explicitly"),
    Operator("pi3", "alignment", T+"alignment.camera_pose_estimate.pi3:pi3_pose", "gpu"),
    Operator("qwen", "annotation", T+"annotation.vlm_caption:annotate", "model_service"),
    Operator("semantic_gate", "annotation", T+"evaluation.multimodal_consistency:screen_rows", limitation="review suggestions, not collision truth"),
    Operator("visual_criteria", "annotation", T+"annotation.vlm_caption.visual_criteria:inspect", "model_service", limitation="observations separate from physical anomalies; manual confirmation required"),
    Operator("visual_criteria_evaluate", "evaluation", T+"evaluation.dataset_statistics.visual_criteria:evaluate", limitation="human-label scope excludes instruction and initial-image requirements"),
    Operator("prompt_video_evidence", "processing", T+"processing.filter.prompt_video_evidence:freeze", limitation="existing video and frame hashes; label-free frozen evidence, not regeneration"),
    Operator("prompt_video_parse", "annotation", T+"annotation.vlm_caption.prompt_video_screening:parse", "model_service", limitation="strict prompt/frame references; independent model responses are not human truth"),
    Operator("prompt_video_summary", "evaluation", T+"evaluation.dataset_statistics.prompt_video_screening:summarize", limitation="reject/review/retain-candidate separate from incomplete execution; human confirmation required"),
    Operator("segments", "segmentation", T+"segmentation.fixed_clip:segmentation", limitation="analysis windows, not action boundaries"),
    Operator("publish", "conversion", T+"conversion.dataset_export:publish", limitation="review only"),
    Operator("sequence_export", "conversion", T+"conversion.dataset_export.sequence_bundle:export_sequence_dataset"),
    Operator("verify", "evaluation", T+"evaluation.manifest_validate.video:verify"),
    Operator("rosbag_ingest", "acquisition", T+"acquisition.real.rosbag_ingest:acquire"),
    Operator("rosbag_prepare", "processing", T+"processing.standardize.sensor_standardize.rosbag:prepare"),
    Operator("rosbag_to_bev", "conversion", T+"conversion.rosbag_to_bev:render_chunk"),
    Operator("rosbag_verify", "evaluation", T+"evaluation.manifest_validate.rosbag:verify_run"),
    Operator("action_align", "alignment", "", availability="not_implemented", limitation="requires calibrated clocks and action semantics"),
    Operator("safety_event_annotate", "annotation", "", availability="not_implemented", limitation="requires ground truth"),
    Operator("event_clip", "segmentation", "", availability="not_implemented", limitation="requires business event definitions"),
])

VIDEO_ORDER = ("register", "quality", "duplicates", "analysis", "source_pose", "vipe", "qwen", "semantic_gate", "segments", "publish")


def validate_video_order(order):
    if tuple(order) != VIDEO_ORDER:
        raise ValueError("video_workflow_requires_preprocess_align_annotate_segment_order")
