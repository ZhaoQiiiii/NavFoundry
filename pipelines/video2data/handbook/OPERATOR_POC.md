> 历史记录：本文描述 2026-12-15 之前的运行；`source_pose` 与 Pi3/Pi3X 已从当前代码删除，保留内容仅用于追溯。

# 数据处理算子与 PoC 执行清单

执行顺序：接入 → 预处理 → 时空对齐 → 标注 → 切分 → 复核发布。预处理产生模型分析窗口，最终 Segment 在标注后落盘。

## 一、切分到底怎么做

| 方式 | 算子与参数 | 输入 → 输出 | 当前状态与验收 |
|---|---|---|---|
| 固定时长 | `processing.prepare_analysis.partition`，`segmentation_strategy=fixed`，`max_seconds=10` | 单调 PTS → 最长 10 秒帧范围；末尾短片段保留 | 支持；不跨 PTS 回退或大于 1 秒的间隔。验收全覆盖、无重叠、末尾不丢帧 |
| 镜头边界 + 固定上限 | `PySceneDetect.ContentDetector(threshold=27)` + `partition`，`segmentation_strategy=hybrid` | 镜头候选、时间异常边界 → 各连续范围内最长 10 秒窗口 | 当前实跑策略；候选边界保守隔离，不能拿镜头变化冒充任务完成 |
| 仅镜头切分 | ContentDetector 候选作为最终边界；长镜头内部仍需模型分析窗口 | 镜头 → 可长于 10 秒的片段 | 待实现；当前配置拒绝 `scene_only`，没有执行结果 |
| 按事件 / 任务切分 | 预期 `segmentation.event_clip`；输入带源帧证据的“接近、绕行、通过”等事件区间 | 已确认事件起止帧 → 事件片段与标签 | 待实现。需先定义事件词表、标注样例和容许边界误差；Qwen 描述不能直接当事件真值 |
| 实际片段导出 | `segmentation.fixed_clip.segmentation` → `common.io.video.extract_clip` | 已对齐、已标注的帧范围 → MP4、JSONL、标注引用 | FFmpeg `trim/setpts`、libx264、CRF 18、preset fast；逐片段重新核对解码帧数 |

运行配置选 `fixed` 或 `hybrid`。其他名称会明确报未实现，不自动退回默认策略。两种策略都保留源帧号和原 PTS。

## 二、逐模块的最小执行规格

| 阶段 / 实现位置 | 输入与关键参数 | 实际方法 | 输出与检查点 |
|---|---|---|---|
| 接入 `tasks/acquisition/synthetic/model_video_ingest` | 绝对路径、来源、预期 SHA-256、指令、sidecar | 核验文件、拷贝后再次验哈希、稳定 Asset ID | source_record、Asset / Episode；哈希不符隔离 |
| 画质 `tasks/processing/filter/media_quality_filter` | 原视频；模糊方差 50、暗/过曝比例 0.8、冻结 1 秒、闪烁差 15 | FFmpeg 全量解码、PTS 单调检查；OpenCV Laplacian、亮度和帧差 | 逐帧指标、异常区间；损坏可隔离，其余是待校准复核提示 |
| 去重 `tasks/processing/clean/video_deduplicate` | 原文件、最多 16 张抽帧指纹；pHash 汉明距离 8 | SHA-256 精确重复、DCT pHash 近重复候选 | 候选配对；不删除原件、不把相似视角直接剔除 |
| 对齐 `tasks/alignment/camera_pose_estimate` | 连续范围、源帧 / PTS；后端 `vipe` 或 `pi3` | ViPE 官方 `pose_only`；或 Demo Pi3 full，interval=3、pixel_limit=200000、原生尺度 | c2w、帧映射、模型及权重记录；有限值、旋转、数量、索引检查。Pi3 未返回内参时为空 |
| 源轨迹 `tasks/alignment/pose_align` | SpatialVID pose / intrinsics / indexes | 按源索引导入，w2c 转 c2w | 数量严格相等，缺失不截断、不外推；源估计值保持原属性 |
| 标注 `tasks/annotation/vlm_caption` | 每秒 2 帧、最多 24 帧、首尾包含 | 本地 Qwen3.5-9B；先盲描述，再用原指令和轨迹摘要比对 | 两次请求与响应、证据帧；截断最多重试一次，失败保留原因 |
| 语义检查 `tasks/evaluation/multimodal_consistency` | 观察、指令、比较结论及证据 | 规则核对前后矛盾、要求覆盖和不可见项 | 相符 / 不符 / 未知；“穿过实体却说绕过”进复核 |
| 发布 `tasks/conversion/dataset_export` | 片段、模型记录、复核记录 | 五类 Manifest Schema；哈希、追加复核、不可变版本 | `review` 包；实际未人工确认的样本保持 pending |
| 验收 `tasks/evaluation/manifest_validate` | 冻结文件、原文件、Marquez 指定 Run | 独立回读文件、解析原始模型响应、查输入输出关系 | 首中尾回查、重复导出、断点/事件重放；流程通过不等于质量全部合格 |

## 三、本次已跑的 case

H20 新目录工作流运行 `9cd1bc0b-bc84-4795-892b-3a5940bec36c`：已有“绕过物体”视频 1 条 + 已登记 SpatialVID 1 条，共约 23 秒源视频。没有重新生成。

| 项目 | 本次实测 |
|---|---|
| 导出片段 | 3 个，保留逐帧来源映射 |
| Pi3 | 绕行视频 192 帧 → 64 个估计位姿；最后一帧没有位姿时明确留空 |
| SpatialVID | 导入 82 个源估计位姿 |
| Qwen | 3 个分析窗口均实际调用并解析；有效结论为 2 个不符、1 个无法判断 |
| 总流程耗时 | 331.655 秒，含模型启动、文件读写及发布；不是纯推理耗时 |
| 主要阶段 | 质检 7.118 秒；Pi3 阶段 22.692 秒；Qwen 阶段 270.018 秒；片段导出 18.927 秒 |
| 血缘 | 10 个阶段 Run 回查通过；pending=0；6 次首/中/尾源帧回查 |
| 人工与训练 | 人工复核 0 条；训练准入关闭 |

只把这两条作为功能 case，不据此宣称几百条吞吐或业务准确率。页面展示实际算子、参数、产物和计时。

## 四、扩到几百条时怎样跑

下一批验证清单建议固定为 **VLN 200 条 Episode + 世界模型 100 条视频**，两类分别统计。VLN 从一个确定版本的经典导航数据集中按 Episode ID 抽取，seed=42；视频使用已获访问权限的 SpatialVID。先锁定路径、哈希和模态，再生成批次清单。

VLN 若只有指令和轨迹 JSON，只验结构、坐标和索引关系；只有图像/视频观测确实可读时，才计入画质与 Qwen 一致性检查。不能将文本行数写成已经处理的视频数。当前 200+100 尚未下载或执行。

| 步骤 | 要保存的结果 | 通过条件 |
|---|---|---|
| 冻结批次 | 数据集版本、200/100 个 ID、来源哈希、模态清单、seed | 输入数量、来源和可读模态核对一致 |
| 先跑 10 条 | 文件、分镜、模型原始响应、片段与帧映射、异常例 | 算子与合同问题解决后再放大 |
| 固定参数跑完整批 | 分阶段 wall time、每类通过/复核/失败数、失败代码 | 数量守恒；每条输入都有结果或明确失败 |
| 人工抽查 | 至少 30 条，覆盖保留、剔除、待复核；另抽查全部严重异常 | 分别统计切分边界问题、语义误判和轨迹失败；复核结果可查 |
| 组织评审 | 5 个代表案例：正常、镜头切换、短尾片段、轨迹失败、语义冲突 | 页面能展示效果、时间、原因和原件来源；再定下一轮参数 |

耗时统一从持久化 OpenLineage START / COMPLETE 时间计算，另列模型响应时间和服务启动时间。输入时长、样本数、请求数、片段数分别统计，不能混为“数据量”。

## 五、当前入口

- 交互式流程与算子总览：http://127.0.0.1:8130/overview （节点详情、实际切分时间轴、分阶段耗时）。
- 页面（本机 SSH 隧道）：http://127.0.0.1:8130/
- 血缘：命名空间 `wfzf_layout_pi3_review_20261023`，版本 `review_8daae41ef3c4c56432f01a25f02adff1`。
- 代码：`video2data/workflows/web_video_to_dataset`；生成端 `nav_generation` 经 Manifest 接入；`video_curation` 保留旧导入兼容。
- 执行：`python -m video2data.framework run --profile <本批配置>`；验收加 `--require-complete`；选择 Pi3 的本机配置可用 `pipelines/video2data/scripts/screening/prepare_pi3_demo.py` 从既有视频清单生成。

仅镜头、事件和动作切分列在待实现清单；这次没有模型训练、TOS 上传或真机动作验收。
