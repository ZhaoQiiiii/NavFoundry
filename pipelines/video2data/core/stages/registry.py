"""从这里看整条视频线的顺序和算法所在位置。

REGISTRY 是“阶段名 → 实现函数”的地址簿，不复制算法。VIDEO_ORDER 是 managed
主链的四个核心阶段：接入、质检、分析、ViPE；export 是终态操作，不是阶段。
"""
from video2data.shared.base import Operator, OperatorRegistry

REGISTRY = OperatorRegistry([
    Operator("register", "acquisition", "video2data.core.stages.register.stage:register"),
    Operator("quality", "processing", "video2data.core.stages.quality.stage:quality"),
    Operator("analysis", "processing", "video2data.core.stages.analysis.stage:prepare_analysis"),
    Operator("vipe", "alignment", "video2data.core.stages.vipe:estimate", "gpu", limitation="ViPE camera pose estimation"),
    Operator("sequence_export", "conversion", "video2data.core.export.sequence_bundle:export_sequence_dataset"),
    Operator("verify", "evaluation", "video2data.core.verify.video:sequence_run_verification"),
])

VIDEO_ORDER = ("register", "quality", "analysis", "vipe")


def validate_video_order(order):
    if tuple(order) != VIDEO_ORDER:
        raise ValueError("video_workflow_requires_preprocess_align_annotate_segment_order")
