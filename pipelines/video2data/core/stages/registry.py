"""从这里看整条视频线的顺序和算法所在位置。

REGISTRY 是“阶段名 → 实现函数”的地址簿，不复制算法。VIDEO_ORDER 是 managed
主链的四个核心阶段：接入、质检、分析、ViPE；export 是终态操作，不是阶段。
"""
from video2data.core.shared.base import Operator, OperatorRegistry
from video2data.core.shared.contracts.video_stages import VIDEO_ORDER

REGISTRY = OperatorRegistry([
    Operator("register", "acquisition", "video2data.core.stages.register.stage:register"),
    Operator("quality", "processing", "video2data.core.stages.quality.stage:quality"),
    Operator("analysis", "processing", "video2data.core.stages.analysis.stage:prepare_analysis"),
    Operator("vipe", "alignment", "video2data.core.stages.vipe:estimate", "gpu", limitation="ViPE camera pose estimation"),
    Operator("sequence_export", "conversion", "video2data.core.stages.export.sequence_bundle:export_sequence_dataset"),
    Operator("verify", "evaluation", "video2data.core.stages.verify.video:sequence_run_verification"),
])


def validate_video_order(order):
    if tuple(order) != VIDEO_ORDER:
        raise ValueError("video_workflow_requires_preprocess_align_annotate_segment_order")

STAGES = {
    "register": ("接入登记", "原文件与来源记录", "校验哈希，建立稳定ID，保留原始副本", "Asset及来源快照"),
    "quality": ("视频质检", "原视频", "完整解码、PTS、画质异常区间检查", "逐帧指标与质检报告"),
    "analysis": ("镜头检测与分析范围划分", "源视频、PTS及质量结果", "检测镜头变化候选，按时间边界和时长上限划范围，不导出切片", "镜头候选、帧号与时间范围；事件切分未执行"),
    "vipe": ("时空对齐：轨迹估计", "原视频及连续推理范围", "运行 ViPE，按源帧与PTS关联", "估计相机轨迹；内参如未返回则为空，非视频ROS同步"),
}
