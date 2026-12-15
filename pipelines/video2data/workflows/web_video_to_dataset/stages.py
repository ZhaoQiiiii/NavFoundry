STAGES = {
    "register": ("接入登记", "原文件与来源记录", "校验哈希，建立稳定ID，保留原始副本", "Asset及来源快照"),
    "quality": ("视频质检", "原视频", "完整解码、PTS、画质异常区间检查", "逐帧指标与质检报告"),
    "analysis": ("镜头检测与分析范围划分", "源视频、PTS及质量结果", "检测镜头变化候选，按时间边界和时长上限划范围，不导出切片", "镜头候选、帧号与时间范围；事件切分未执行"),
    "vipe": ("时空对齐：轨迹估计", "原视频及连续推理范围", "运行 ViPE，按源帧与PTS关联", "估计相机轨迹；内参如未返回则为空，非视频ROS同步"),
}

# Legacy video_curation publication labels; managed runs never iterate these.
LEGACY_STAGES = {
    "register": STAGES["register"],
    "quality": STAGES["quality"],
    "duplicates": ("重复检测", "文件哈希与抽帧pHash", "比较精确重复和近重复候选", "候选配对清单，不删除原件"),
    "analysis": STAGES["analysis"],
    "vipe": STAGES["vipe"],
    "caption": ("内容标注与指令比对", "源视频抽帧、对齐轨迹与参考指令", "先描述可见内容，再比较指令", "源帧范围内的描述、结论和证据"),
    "semantic_gate": ("语义冲突检查", "独立描述、指令比对与证据帧", "检查前后冲突、要求覆盖及不可观察条件", "原始结论不改，另存有效筛选结果"),
    "segments": ("标注后切分", "源视频、分析范围、轨迹与标注状态", "按已标注范围导出视频，关联轨迹和Caption；时长上限由配置决定", "Segment视频、逐帧映射与标注引用"),
    "publish": ("冻结发布", "处理结果及复核记录", "锁定文件、版本和样本处置状态", "只用于复核的数据包"),
}

