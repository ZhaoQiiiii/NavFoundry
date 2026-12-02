# 架构与交接约定

本仓库按张航确认的数据产线架构演进。依据是 `handbook/ARCHITECTURE.md`、
`drone_pipeline/configs/architecture.json` 和用户确认的原始职责树。

- 保留 common、drone_pipeline（configs/schemas/nav_generation/workflows/tasks）、review、deploy 及旧 WM/WAM 的职责边界。
- tasks 保留 acquisition、processing、alignment、annotation、segmentation、conversion、evaluation 七类职责。新算法放入对应目录，不能为了单个 case 搬回 video_curation 或新增一套并行平台。
- 视频顺序固定为接入、预处理、时空对齐、标注、切分、转换/评估与复核发布。预处理的分析窗口不是正式 Segment。ROS 独立分支保留自己的依赖关系。
- 生成子系统通过 generation Manifest 交接，接入层只登记结果；来源适配、模型适配与工作流编排分别扩展。
- 如需改变以上目录职责或主顺序，先向用户说明具体原因和影响，取得明确指示。新增算子和修复现有实现无需为常规实现细节再次确认。
- 每次新增或迁移模块，同步架构清单、接口说明、回归测试和可视化；执行 `python -m drone_pipeline.framework architecture` 检查实际路径、注册入口和运行顺序。
- 实现状态与运行证据分开；保留原作者/交接源码的来源记录。规划能力不建空函数假装实现；失败不能改成通过。
- 历史输入、代码快照、发布版本不覆盖。凭据、业务视频、bag 和权重不进入 Git；使用已有源码导出检查。

现有旧分支兼容性优先。架构检查仅约束已迁移的新分支，不以整洁为由批量重构 WM/WAM。
