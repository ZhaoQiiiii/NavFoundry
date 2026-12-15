> 历史记录：本文描述 2026-12-15 之前的运行；`source_pose` 与 Pi3/Pi3X 已从当前代码删除，保留内容仅用于追溯。

# 完整 Caption 与多来源视频批次

> 取样修正：下文 200 条是旧批次记录，其中 120 条短图片拼接样本已移出当前主展示，不再作为连续视频处理效果。当前改法见 [视频和轨迹取样修正](SAMPLING_POLICY.md)。历史文件和血缘不删除。

每个分析范围先让模型独立看画面，直接返回 `observation.caption`：一整段中文，说明环境、主要对象、运动顺序和结束画面。`short_caption` 只用于列表标题。没有完整 Caption、出现换行列表、证据帧越界都记为失败，不由页面补写。参考指令在第二次调用中才提供；判断不能倒过来改写第一次观察。

预处理用 `scene_detector=adaptive_fade`：AdaptiveDetector 检测相邻画面变化相对附近平均变化的突增，ThresholdDetector 检测经过暗场的淡入淡出。记录 CSV 分数、边界前后 JPEG 和起止原因。它们检测镜头，不识别动作事件；闪光、遮挡仍可能误触发。默认局部比值 3、最低内容变化 15、淡入淡出阈值 12、最短镜头 15 帧。阈值可配置，尚未针对业务校准。固定 10 秒仅用于过长镜头的推理预算；时间异常和实际镜头边界优先。这里只划分析范围，完成轨迹与标注后才导出 MP4。

算法参考：https://www.scenedetect.com/docs/latest/api/detectors.html

## 文件接口

输入清单：`{"inputs": [...]}`，每条有唯一 sample_id、视频 path/SHA-256、来源、配套文件及授权状态。连续图像生成的预览视频必须另存原帧号、原时间信息和演示帧率，不能称为原始采集视频。

冻结结果中，`outputs/index.json` 列出每个片段。对应 `outputs/<segment_id>/bundle.json` 引用 MP4、完整 Caption JSON、轨迹 JSON 和逐帧来源 JSONL，全部附 SHA-256。轨迹只取对应分析范围的实际估计点；缺失不插值。Caption 原文与模型响应一致。人工状态与模型结论分开，训练准入关闭。

## 启动入口

在仓库根目录运行，先指定 `PIPELINE_PYTHON` 为部署环境的 Python。密钥通过该配置指定的环境变量注入，不放配置或命令参数中。

```bash
# 数据准备；不同来源各自有界下载与来源清单
bash pipelines/video2data/scripts/pipeline/prepare_samples.sh --help
# 初始化。返回的 run_id 后续都要显式传入
bash pipelines/video2data/scripts/pipeline/run_stage.sh init --config /absolute/batch.json
# 任意阶段只读取已完成的上游，不自动启动前后步骤
bash pipelines/video2data/scripts/pipeline/run_stage.sh step --config /absolute/batch.json --run-id UUID --stage annotation
# 可选阶段：register quality duplicates analysis trajectory caption semantic_gate segmentation publish
bash pipelines/video2data/scripts/pipeline/run_stage.sh stages --config /absolute/batch.json --run-id UUID
bash pipelines/video2data/scripts/pipeline/run_stage.sh result --config /absolute/batch.json --run-id UUID --stage annotation
bash pipelines/video2data/scripts/review/serve_results.sh --config /absolute/batch.json --run-id UUID --port 18139
# 打开 /results；按视频和片段切换，播放 / Caption / 轨迹同步查看
bash pipelines/video2data/scripts/pipeline/run_batch.sh prepare --plan /absolute/plan.json
bash pipelines/video2data/scripts/pipeline/run_batch.sh run --plan /absolute/plan.json
bash pipelines/video2data/scripts/pipeline/run_batch.sh status --plan /absolute/plan.json
bash pipelines/video2data/scripts/reports/summarize_batch.sh --plan /absolute/plan.json --output /absolute/batch_report.json
bash pipelines/video2data/scripts/review/serve_collection.sh --plan /absolute/plan.json --port 18139
```

批次计划包含 root、template 和 datasets（每项 name、inputs，可选 template）。单组最多 64 条，可分别运行 `--dataset NAME`。阶段进程返回状态、耗时和样本计数；续跑重新校验阶段产物，不仅看文件存在。改代码/参数要新建批次目录；已发布版本只读。当前只给共享模型开最多两个并发请求，本地轨迹任务串行，不抢占别人的服务。

新增实现仍位于原框架：acquisition/web_video_ingest 负责取样；processing/prepare_analysis 负责镜头范围；annotation/vlm_caption 负责模型；conversion/dataset_export/media_bundle.py 负责输出；workflows/web_video_to_dataset/batch.py 负责调度；review 负责展示。启动脚本不复制算法。

## 本次批次

目标配额：SpatialVID 原视频 30 条，内部历史生成视频 50 条，TartanAir V2 和 AU-AIR 原生图像序列各 60 条，共 200 条；另有 3 条独立讲解回归样例。图像序列按 10 FPS 生成检查 MP4，来源图像和原始时间说明保留，不据此计算真实速度。TartanAir 从多种环境的非重叠序列中取样；AU-AIR 保留原图像序号与标注时间，来源帧是否连续需要按记录判断。实际完成数以汇总报告为准，不能把配额当成结果。

下载、运行和页面服务使用各自固定代码副本。运行启动后不修改该副本；UI 改动不会改变在跑批次的代码摘要。开发源码可继续修正，下一批次重新冻结。

计划在统一配置的 `workflows.caption_multisource` 段维护（默认见 `pipelines/video2data/configs/base.yaml`）：`root`、可选的 `template` 和每组 `datasets` 的输入清单路径；不填 `template` 时默认使用同一份统一配置的视频模板。`datasets` 是列表，覆盖时整体替换。每组输入独立，增加新数据集时新增来源适配器并输出同一 inputs 合同，不复制整条工作流。不要把密钥写入配置。

注意：仅有生成请求文件而未明确提供参考指令时，本轮照常输出观察 Caption 和轨迹，指令一致性保持无法判断。生成 Prompt 只能作为生成意图，不能当作画面已经做到的证明。

## 2026-10-26 实跑结果

正式批次已验收 200 条输入、220 个输出片段。每段均有模型直接生成的完整 Caption、视频文件、对应轨迹和逐帧来源记录。每组 10 个实际阶段 Run 已回查，待补发血缘事件为 0。3 条讲解回归样例另计，不充入这 200 条。

| 来源 | 输入 | 输出片段 / 完整 Caption | 有轨迹的输入 | 阶段耗时合计 |
|---|---:|---:|---:|---:|
| SpatialVID 原视频 | 30 | 45 | 30 | 14.16 分钟 |
| 内部历史生成视频 | 50 | 50 | 50 | 5.00 分钟 |
| AU-AIR 图像序列（8 组来源） | 60 | 60 | 60 | 6.23 分钟 |
| TartanAir 图像序列（20 组来源） | 60 | 65 | 60 | 6.56 分钟 |

耗时由每个阶段进程实测相加，含模型请求等待、导出和验收，不含下载、环境搭建，也不是 GPU 使用时长。逐阶段秒数见同目录 `caption_multisource_20261026.results.json`。

其中 80 条是原视频，120 条是从来源图像构成的检查序列；AU-AIR 每条 16 张，TartanAir 每条 32 张，不能据此声称测了 200 个独立航次或完整长视频。TartanAir 覆盖白天房屋、夜间房屋、矿洞。SpatialVID 保留原估计轨迹，其余使用 Pi3X；本批均调用共享 DeepSeek1017 生成完整 Caption。

镜头算法在这批中提出 6 处候选（SpatialVID 1 处、TartanAir 5 处），另有长镜头超过时长上限产生的分析范围。已保存分数和边界前后画面。抽看 SpatialVID 的第 500 帧候选，前后仍是同一片雪林；TartanAir 夜间窗口也可能因变暗触发淡出检测。因此候选仍要复核，不能把这 6 处写成已经确认的换场。事件切分未执行，全部数据尚未人工确认、训练准入关闭。

页面：http://192.168.71.182:8138/results （公司同一 Wi-Fi；本机也可用 http://127.0.0.1:8138/results）。选择数据集、样本和片段，可看视频与轨迹、下载完整 Caption 或交接清单，并回查当前帧。下载按钮直接取冻结文件，已抽查文件哈希和模型原文一致。页面只读，不会触发计算。

H20 数据和中间态：`/diff/workspace/miles-caption-multisource-20261026`。本批实际运行代码固定在 `/home/ubuntu/miles-caption-multisource-20261026/app`；供后续新批次使用的修正版源码和脚本位于同级 `release-app`。不要用新代码覆盖运行中的副本。新运行应复制示例 plan 并换新的 root；已有 plan 再执行只复核现有发布，不重新消耗模型。

启动、恢复、脚本说明见上方。没有显式参考指令的样本，仍提供视频描述和轨迹，但一致性判断保持“无法判断”；本轮验收证明处理与回查完成，不证明每条模型判断正确。
