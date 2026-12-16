"""从这里看整条视频线的顺序和算法所在位置。

REGISTRY 是“阶段名 → 实现函数”的地址簿，不复制算法。VIDEO_ORDER 是 managed
主链的四个核心阶段：接入、预处理、分析、ViPE；export 是终态操作，不是阶段。
LEGACY_VIDEO_ORDER 保留旧 video_curation 的 9 阶段顺序，只服务
publish_legacy=True 的兼容路径。vipe 是历史阶段键，当前固定使用 ViPE；
caption 等旧阶段仍在 REGISTRY 中供 legacy 使用，但不在 managed 主链。
availability=not_implemented 的条目只有能力说明，不能当作已执行的算子。
"""
from video2data.shared.base import Operator, OperatorRegistry

T = "video2data.shared.tasks."
REGISTRY = OperatorRegistry([
    Operator("register", "acquisition", "video2data.core.stages.register:register"),
    Operator("quality", "processing", "video2data.core.stages.quality:quality"),
    Operator("duplicates", "processing", T+"processing.clean.video_deduplicate:duplicates"),
    Operator("analysis", "processing", "video2data.core.stages.analysis:prepare_analysis"),
    Operator("vipe", "alignment", "video2data.core.stages.vipe:estimate", "gpu", limitation="ViPE camera pose estimation"),
    Operator("caption", "annotation", T+"annotation.vlm_caption:annotate", "model_service"),
    Operator("semantic_gate", "annotation", T+"evaluation.multimodal_consistency:screen_rows", limitation="review suggestions, not collision truth"),
    Operator("segments", "segmentation", "video2data.core.stages.export.segmentation:segmentation", limitation="analysis windows, not action boundaries"),
    Operator("publish", "conversion", "video2data.core.stages.export:publish", limitation="review only"),
    Operator("sequence_export", "conversion", "video2data.core.stages.export.sequence_bundle:export_sequence_dataset"),
    Operator("verify", "evaluation", "video2data.core.verify.video:verify"),
    Operator("action_align", "alignment", "", availability="not_implemented", limitation="requires calibrated clocks and action semantics"),
    Operator("safety_event_annotate", "annotation", "", availability="not_implemented", limitation="requires ground truth"),
    Operator("event_clip", "segmentation", "", availability="not_implemented", limitation="requires business event definitions"),
])

VIDEO_ORDER = ("register", "quality", "analysis", "vipe")
LEGACY_VIDEO_ORDER = ("register", "quality", "duplicates", "analysis", "vipe",
                      "caption", "semantic_gate", "segments", "publish")


def validate_video_order(order):
    if tuple(order) != VIDEO_ORDER:
        raise ValueError("video_workflow_requires_preprocess_align_annotate_segment_order")
