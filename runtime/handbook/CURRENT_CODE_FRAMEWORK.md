# 当前代码框架

核对日期：2026-11-04。按本地仓库的实际实现整理，不代表所有分支都已通过生产验收。

**主框架保持原来的七类职责。现在需要读懂三部分：完整数据处理主线、生成视频筛查实验、结果与人工复核页面。** 当前优先采用的 Terra 直接看帧方法仍有会话内复看和仓库外脚本，还没有等价的一键自动 runner；后来的 Terra/Luna 分窗口和整段 runner 是另外的实验。

## 1. 先找到正确的目录

本机源码仓库：`/Users/miles/Documents/Codex/repos/drone-data-pipeline`。

早期工程、冻结实验、原帧和页面数据保留在旧工作区的 `work/` 中；旧工作区绝对路径见第 5 节。旧文档中的 `implementation/data_pipeline_new/` 是历史源码位置，当前读代码从本仓库开始。下面的树只列实际存在的主要目录；完整能力及规划项见 [ARCHITECTURE.md](ARCHITECTURE.md)。

```text
drone-data-pipeline/
├── common/                       共用机制
│   ├── contracts/                TaskContext / TaskResult、Manifest 校验
│   ├── core/                     基类、算子注册表
│   ├── io/、data_io/              文件和视频读写；保留旧接口
│   ├── inference/                共享模型客户端、Codex 独立会话适配
│   ├── storage/                  哈希、原子写入、本地及对象存储接口
│   ├── lineage/                  OpenLineage 事件、outbox、补发与查询
│   └── utils/                    日志和耗时记录
├── drone_pipeline/
│   ├── framework/                主 CLI、工作流选择、架构检查
│   ├── configs/                  来源、模型参数、工作流与架构清单
│   ├── schemas/                  Asset / Episode / Segment / Dataset / Generation
│   ├── nav_generation/           Prompt、生成服务、生成结果交接
│   ├── multisource/              尚未完全收口的多来源适配
│   ├── workflows/                编排、运行、恢复
│   │   ├── web_video_to_dataset/ 完整视频主线及筛查实验
│   │   ├── generated_video_to_review/
│   │   └── mine_rosbag_to_dataset/
│   ├── tasks/                    算法及处理规则
│   │   ├── acquisition/          接入、来源与原件登记
│   │   ├── processing/           质检、去重、抽帧与证据准备
│   │   ├── alignment/            来源轨迹对齐、ViPE / Pi3 / Pi3X
│   │   ├── annotation/           Caption、画面筛查、Prompt 核对
│   │   ├── segmentation/         标注后导出片段
│   │   ├── conversion/           复核包导出、ROS 转 BEV
│   │   ├── evaluation/           汇总、人标对照、独立验收
│   │   └── registry.py           阶段名称、实现函数、主执行顺序
│   └── video_curation/           旧路径兼容入口
├── review/                       展示数据发布、复核和回查服务
├── web/                          页面与静态资源：pages/ 与 assets/
├── deploy/                       环境检查、模型服务与局域网部署辅助
├── scripts/                      薄启动脚本和批次控制器
├── handbook/                     操作说明、方法与历史实验报告
├── tests/                        合同、恢复、证据、页面与架构测试
├── core/                         旧基类路径，仍有分支使用
├── wm_pipeline/、wam_pipeline/    旧业务线，未整体迁入新框架
└── pyproject.toml                包定义及旧 WM 所需的完整依赖
```

## 2. 各层如何连接

```mermaid
flowchart TB
    Sources[已有视频 / 数据集 / 生成清单 / ROS bag] --> Entry[framework CLI 或分支启动脚本]
    Entry --> Flow[workflows：选择步骤、调度、恢复]
    Flow --> Tasks[tasks：按七类职责处理数据]
    Flow --> Common[common：合同、文件、计时、模型适配]
    Tasks --> Files[原件引用、产物、Manifest、模型原回答]
    Flow --> Lineage[OpenLineage outbox → Marquez → PG]
    Files --> Eval[evaluation：独立校验与对照统计]
    Eval --> Publish[review 发布器：生成页面所需 JSON]
    Files --> Page[review：视频、轨迹、Caption、证据和人标]
    Publish --> Page
    Lineage --> Page
    Page --> Human[人工复核记录 → 新版清单或复核包]
```

- `tasks` 决定具体怎么处理，`workflows` 决定调用顺序和恢复方式。
- `review` 展示已落盘结果；生成页面不等于重新推理。人工写入入口只保存复核意见。
- 模型调用成功、内容判断、人标结论、训练准入是不同字段。发布的 review 包不是已验收训练集。
- 通用主 CLI 只注册三类主工作流。历史筛查通过自己的模块入口启动，并非全部经 `framework run` 调用。

## 3. 完整视频主线：从一个视频走到复核包

入口：[framework/__main__.py](../drone_pipeline/framework/__main__.py) → [framework/config.py](../drone_pipeline/framework/config.py) → [workflows/web_video_to_dataset](../drone_pipeline/workflows/web_video_to_dataset/__main__.py)。

```mermaid
flowchart LR
    A[接入登记] --> B[预处理：质检、去重、划分析范围]
    B --> C[时空对齐：来源轨迹或轨迹估计]
    C --> D[标注：Caption、内容检查]
    D --> E[标注后切分]
    E --> F[冻结复核包]
    F --> G[独立回读验收 / 人工复核]
```

实际顺序由 [registry.py](../drone_pipeline/tasks/registry.py) 的 `VIDEO_ORDER` 和 [workflow.py](../drone_pipeline/workflows/web_video_to_dataset/workflow.py) 的 `Workflow.operations()` 共同约束。单步入口在 [manual.py](../drone_pipeline/workflows/web_video_to_dataset/manual.py)。

| 阶段键 | 实际处理 | 实现位置（均在 `drone_pipeline/tasks/` 下） | 主要输出 |
|---|---|---|---|
| `register` | 核对原文件、生成或数据集来源 | `acquisition/synthetic/model_video_ingest/` | 原件引用、SHA-256、样本身份 |
| `quality` | 解码、PTS 和基础画质检查 | `processing/filter/media_quality_filter/` | 指标、异常区间 |
| `duplicates` | SHA-256、pHash 重复候选 | `processing/clean/video_deduplicate/` | 候选配对，原件保留 |
| `analysis` | 镜头变化候选、时间边界和分析范围 | `processing/prepare_analysis/` | 起止帧、时间；此处不导出切片 |
| `source_pose` | 导入来源轨迹并对应源帧 | `alignment/pose_align/` | Pose、内参及帧映射 |
| `vipe` | 缺来源轨迹时按配置估计 | `alignment/camera_pose_estimate/` | ViPE / Pi3 / Pi3X 输出及尺度说明 |
| `qwen` | 完整 Caption 与内容核对 | `annotation/vlm_caption/` | 描述、判断、原回答和证据 |
| `semantic_gate` | 检查描述、结论和证据的冲突 | `annotation/task_annotate/`；注册入口经 `evaluation/multimodal_consistency/` | 独立的有效判断与限制 |
| `segments` | 根据已标注范围导出视频 | `segmentation/fixed_clip/` | MP4、逐帧映射、轨迹与标注引用 |
| `publish` | 冻结文件和处置记录 | `conversion/dataset_export/` | 版本化 review 包 |
| 独立 `verify` | 回读产物、模型证据和相关血缘 | `evaluation/manifest_validate/` | 验收结果及失败原因 |

`qwen`、`vipe` 是历史阶段键。实际使用的模型看配置和本次响应记录。`fixed_clip` 目录同时承载 fixed / hybrid 导出，不能仅凭目录名认定按固定帧数切分。事件或动作切分还没实现。

已有完整视频要单独重查画面时，可以复用来源和帧证据，不必重跑轨迹、Caption 或片段导出。ROS/BEV 有自己的依赖，不强套视频顺序。

## 4. 最近的筛查实验分别放在哪里

编排目录统一为 `drone_pipeline/workflows/web_video_to_dataset/`，提示词与回答解析主要放在 `drone_pipeline/tasks/annotation/vlm_caption/`。下表是代码位置，不是推荐同时运行这些版本。

| 方法 | 编排入口 | 算子或协议 | 当前用途 |
|---|---|---|---|
| DeepSeek 五路专项 | `badcase_specialists.py` | `badcase_specialists.py`、`badcase_evidence.py` | 历史基线及复查实验 |
| 画面物理检查 | `physical_screening.py` | `physical_screening.py` | 画面判断与任务完成度分开 |
| Qwen 人标分类 / 连续帧 | `feedback_regression.py`、`visual_criteria.py` | `feedback_criteria.py`、`feedback_temporal.py`、`visual_criteria.py` | 分类对照和密集证据实验 |
| 自动定位与 A/B/C/D | `local_screening.py` | `local_screening.py`；证据在 `processing/filter/local_evidence.py` | 定位、固定裁剪、跟踪、提示词对照 |
| DeepSeek Caption 对照 | `caption_comparison.py` | `lingbot_caption.py` | 完整描述对照，不是物理异常验收 |
| 五模型 Prompt—视频核对 | `prompt_video_screening.py` | `prompt_video_screening.py` | 分窗口独立检查，冻结输入和模型身份 |
| Terra / Luna 并行调度 | `parallel_prompt_screening.py` | 复用上一行协议 | 只改变调度，不代表四个专家投票 |
| Terra / Luna 整段两阶段 | `whole_video_screening.py` | 复用核对协议，先画面后 Prompt | 单独实验，不等于直接看帧版 |
| 未定项逐帧复查 | `dense_review.py` | `dense_review.py`、`dense_review_windows.py`、`dense_review_normalize.py` | 补证据后判断；证据不足仍不能算确认异常 |

通用证据准备在 [prompt_video_evidence.py](../drone_pipeline/tasks/processing/filter/prompt_video_evidence.py)、[temporal_evidence.py](../drone_pipeline/tasks/processing/filter/temporal_evidence.py)、[dense_review_evidence.py](../drone_pipeline/tasks/processing/filter/dense_review_evidence.py)。各实验保存自己当时用过的证据和参数，不能拿新输入解释旧结果。

模型接入还没有完全统一：

- Codex 非交互视觉调用在 [common/inference/codex_cli.py](../common/inference/codex_cli.py)，一请求一新会话，保存回答、耗时及会话中的实际模型记录。
- 主视频线共享模型客户端在 [common/inference/gateway.py](../common/inference/gateway.py)。Prompt 筛查仍有独立的 `prompt_video_screening.maas_call()`；不要误认为所有 MaaS 请求都已经经同一个客户端。
- 本地轨迹服务在 `deploy/models/`，其算法适配在 `tasks/alignment/camera_pose_estimate/`。

## 5. 优先使用的 Terra 直接看帧版，代码收到了哪一步

这版的实际链路是：抽帧与拼图 → Terra 在会话里查看 → 写逐条观察 → 整理人标对照页。它不是 `whole_video_screening.py`，也不能靠给后者改一个模型名来复现。

旧工作区：

```text
/Users/miles/Documents/Codex/migrated-from-rain-MS-7E30-2026-08-31/projects/Documents-Codex/2026-08-24/1-agent-world-model-2-6-2
```

| 部分 | 当前位置 | 状态 |
|---|---|---|
| 原批次抽帧和拼图 | 旧工作区 `work/Video360_ManualFrameReview_20261030/extract.py`、`extract_all_frames.py` | 历史脚本，有批次路径依赖；重跑会写原目录，不能当新任务启动器 |
| 看过的范围、逐条观察 | 同目录 `full_frame_manifest.json`、`review.json` | 冻结历史证据，含连续帧和约 0.1 秒采样两种覆盖 |
| 模型实际查看 | 原 Terra 会话记录 | 仍含交互判断，未封装为固定独立会话协议 |
| 版本展示数据 | 旧工作区 `work/Video360_FeedbackReview_20261030/terra_visual.json` | 对照页消费的归档结果 |
| 通用版本阅读页面 | 本仓库 `web/frontend/pages/prompt_human.html`、`web/frontend/assets/prompt_human_models.js` | 已有页面代码，可切换历史版本 |
| Terra 专页 | 本仓库 `web/frontend/pages/terra_human.html`；生成脚本在旧工作区 `work/Video360_TerraHuman_20261103/build.py` | 页面纳入本次源码交付；生成脚本尚未收口 |

[assistant_visual.py](../drone_pipeline/tasks/evaluation/dataset_statistics/assistant_visual.py) 是另一批“12 帧加疑点加密”记录的校验与导出器，不会调用 Terra，也不是混合密度复看版的自动执行器。

下一步沿原职责补齐：在 `processing/filter` 固化抽帧和局部证据，在 `annotation/vlm_caption` 固化直接观察协议，在 `workflows/web_video_to_dataset` 接单条执行和恢复，在 `evaluation/dataset_statistics` 做盲测对照。先验证能复现已有有用观察，再称为可自动运行的基线。本次只整理框架，没有新启模型任务。

## 6. 前端不是一套服务：看清页面由谁生成

```mermaid
flowchart LR
    Runs[实验文件与模型原回答] --> Stats[evaluation：校验、汇总、人标关联]
    Human[原人标与原生成 Prompt] --> Stats
    Stats --> Publishers[review 中的 publish / monitor 模块]
    Publishers --> Viewer[展示目录：HTML、JS、JSON、媒体引用]
    Viewer --> Static[static_server：视频播放与证据跳转]
    Pipeline[主线冻结复核包] --> Service[web.backend.server / collection]
    Service --> Main[results / manual / intermediates / lineage]
```

| 想看什么 | 页面 / 路由 | 代码及数据来源 |
|---|---|---|
| 完整处理结果、单步过程 | `/results`、`/manual`、`/intermediates` | `web/backend/server.py`、`collection.py`、`service.py`；读取主线复核包 |
| 主线架构、血缘、耗时 | `/architecture`、`/lineage`、`/timing` | `web/frontend/pages/architecture.html` 等；架构读同一份 `configs/architecture.json` |
| 中文 Prompt、人标、历史版本 | `prompt_human.html` | `publish_prompt_human.py` 生成 `prompt_human.json`、归档索引；页面按需读逐条历史结果 |
| Terra 直接看帧版专页 | `terra_human.html` | `terra_human_summary.json` + `terra_visual` 归档 |
| 本轮模型与人标逐条对照 | `live_human_compare.html` | `prompt_screening_human.py`；读取配置指定的各版本 |
| 执行进度与完整回答 | `live_execution.html`、`live_results.html` | `prompt_screening_monitor.py`、`prompt_screening_results.py` |
| 逐帧复查结果 | `dense_review.html` | `web/backend/dense_review.py` 发布复查展示数据 |

源码目录里的 HTML 不是全部运行数据。静态服务需要指向已经发布好的展示目录，不能只把 `web/frontend/pages/` 目录开成网站就认为有完整结果（配套 JS/CSS 在 `web/frontend/assets/`）。`static_server` 默认只读；显式配置 `--review-root` 才启用受限的人工复核写入接口。资源定位、路由与部署约定见 [web/README.md](../../web/README.md)。

## 7. 文件、状态与血缘

主线使用 `Asset → Episode → Segment → Dataset Version` 的文件合同；`TaskContext` 固定 Run、代码和参数摘要，`TaskResult` 分别保存执行状态、质量状态、复核状态。实现见 [common/contracts](../common/contracts/__init__.py)。旧分支和专项实验仍有独立格式，尚未全部统一。

典型 Prompt 筛查批次：

```text
<batch>/
├── FROZEN.json、input.jsonl       输入、代码、协议和证据身份
├── models/<model-lane>/
│   ├── index.json                样本级结果
│   ├── execution.json            调度 / 执行进度
│   ├── verification.json         该模型组的文件与原回答验收
│   └── calls/<sample>/<window>/<phase>/
│       ├── latest.json           最近一次状态及产物摘要
│       └── attempt_001/          request/result、原回答、模型身份与耗时
└── 其他冻结配置与证据索引
```

这是结构示意，不要求所有实验使用同一文件名。恢复时核对视频、证据、模型、Prompt 和代码摘要；已成功且摘要匹配的结果才复用。冻结实验恢复应使用该批代码快照，不能直接用更新后的仓库覆盖执行。

血缘事件由 [common/lineage/client.py](../common/lineage/client.py) 先写 outbox，再发 Marquez；PG 保存血缘服务元数据，视频和帧级映射仍在文件清单中。各分支血缘覆盖需要按自己的验收记录核实，不能因为网页能打开就视作全部补齐。业务数据库、LAS/EMR/VKE 等平台交付边界见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 8. 启动与检查入口

以下命令在仓库根目录执行。`python` 指向项目环境；本机系统 `python3` 是 3.9 且缺 PyYAML，不能直接作为当前框架运行环境。项目要求 Python ≥3.10；CPU 依赖见 [drone_pipeline/requirements.txt](../drone_pipeline/requirements.txt)。根 `pyproject.toml` 还包含旧 WM 的 CUDA 依赖，读页面或做框架检查不需要先安装整套 GPU 环境。

只读检查：

```bash
PYTHONPATH=runtime python -m drone_pipeline.framework architecture
PYTHONPATH=runtime python -m drone_pipeline.framework operators
python scripts/maintenance/export_architecture_docs.py --check
```

主线单步模板，先配置 `PIPELINE_PYTHON`、配置文件路径及已初始化的 `RUN_ID`：

```bash
bash scripts/pipeline/run_stage.sh stages --config "$VIDEO_CONFIG" --run-id "$RUN_ID"
bash scripts/pipeline/run_stage.sh step --config "$VIDEO_CONFIG" --run-id "$RUN_ID" --stage quality
bash scripts/pipeline/run_stage.sh result --config "$VIDEO_CONFIG" --run-id "$RUN_ID" --stage quality
```

`step` 真正执行指定阶段；`stages` 和 `result` 查询已有状态。初始化、新建完整运行、模型配置及依赖要求见 [MANUAL_STAGES.md](MANUAL_STAGES.md)。

| 任务 | 入口 | 是否会启动计算 |
|---|---|---|
| 查看主线入口参数 | `bash scripts/pipeline/run_stage.sh --help` | 否 |
| 新建 / 恢复整个视频主线 | `PYTHONPATH=runtime python -m drone_pipeline.framework run/resume --profile …` | 是；动作选其一 |
| 批次多数据集处理 | `bash scripts/pipeline/run_batch.sh --help` | help 不执行；run 会执行 |
| 已冻结 Prompt 筛查 | `bash scripts/screening/run_prompt_video_screening.sh --help` | run / resume 会调用模型；status / verify 不推理 |
| 整段两阶段实验 | `PYTHONPATH=runtime python -m drone_pipeline.workflows.web_video_to_dataset.whole_video_screening --help` | run 会调用模型 |
| 逐帧复查 | `PYTHONPATH=runtime python -m drone_pipeline.workflows.web_video_to_dataset.dense_review --help` | run / advance 会调用模型 |
| 独立核验复查文件 | `PYTHONPATH=runtime python -m drone_pipeline.tasks.evaluation.dataset_statistics.verify_dense_review --root …` | 不调用模型，核验后写验收报告 |
| 发布中文 Prompt / 历史版本页 | `PYTHONPATH=runtime python -m web.backend.publish_prompt_human --help` | 不推理，读取已有翻译和归档；生成翻译是另外一步 |
| 发布实时人标对照 | `PYTHONPATH=runtime python -m web.backend.prompt_screening_human --config … --output … --once` | 不推理，写一次展示快照 |
| 启动已有静态展示 | `PYTHONPATH=runtime python -m web.backend.static_server --root … --host 0.0.0.0 --port 8147` | 不推理；先检查端口是否被现有服务占用 |

`run/resume` 是文档中的动作选项，不是一个字面参数。上述带省略号的命令需替换真实路径；本次仅检查入口与帮助，不新启动批次或服务。

## 9. 后续整理的优先级

1. **先补齐 Terra 直接观察的可复现入口。** 保留历史记录，做新协议、小样本回归和独立样本验证；仍放进现有七类职责，不另建系统。
2. **统一实验登记。** 固定版本、模型、输入摘要、结果路径和评估口径，让页面从登记读取；逐步减少散落在 `work/` 的发布脚本与路径。
3. **再收口通用机制。** 逐步统一 MaaS 客户端、请求恢复、结果合同；旧版本保持冻结，适配后经回归再切换。
4. **补部署缺口。** 核查安装包中的前端 JS 资源、可复现环境、业务元数据与平台接入；不把源码中“有文件”当成已部署可交付。

新增来源看 `acquisition`；换模型看适配器和 `annotation/alignment`；新增流程看 `workflows`；新增指标看 `evaluation`；页面只消费结果。事件切分、自动删帧、真实动作对齐等规划能力见完整架构目录，当前不要作为已实现步骤启动。

## 10. 这次核对了什么

核对注册表、实际 `Workflow.operations()`、各分支 argparse 入口、模型适配、页面发布器与历史 Terra 脚本。架构检查通过：128 个现有路径、24 个注册项，注册项包含明确标为未实现的能力。8 个 CLI 的帮助入口通过；本文本地链接及生成文档同步检查通过；`test_architecture.py`、`test_framework.py`、`test_layout.py` 共 22 项测试通过。

核验记录位于旧工作区 `work/Code_Framework_20261104/verification.json`。检查使用已有项目环境，没有新启动模型任务；入口可导入、架构检查通过不等于各模型服务均可用。
