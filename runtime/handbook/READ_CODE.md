# 按一个视频读懂代码

先打开 `drone_pipeline/tasks/registry.py`。它只有一页，列出了阶段顺序和每个算法的位置。接下来按下面的路线读，不用一开始看完整个仓库。

本批 200 条输入来自 SpatialVID、内部生成视频、AU-AIR 和 TartanAir，结果及取样边界见 [批次说明](CAPTION_BATCH.md)。这里讲的是后续运行可用的源码；已运行批次使用当时冻结的代码，补注释不会改写它的历史记录。

## 1. 先看整体关系

```mermaid
flowchart TD
    S[来源适配：视频 / 连续图像 / 生成清单] --> I[输入清单：路径、哈希、来源]
    I --> W[工作流：单步或批量启动]
    W --> P[预处理：画质、重复、镜头候选与分析范围]
    P --> A[对齐：导入源轨迹 / Pi3X 或 ViPE 估计]
    A --> N[标注：完整 Caption、指令比对、冲突检查]
    N --> C[切分：按已标注范围导出视频]
    C --> D[复核包：视频 + Caption + 轨迹 + 帧映射]
    D --> R[结果页面：查看、下载、回查]
    W -.每个实际阶段.-> L[OpenLineage 事件 → 本地 outbox → Marquez → PostgreSQL]
```

`tasks` 是做事的函数，`workflows` 决定什么时候调用，`common` 负责共用的存储和血缘，`review` 把真实结果展示出来。它们的职责不变。ROS/BEV 是独立分支，旧 WM/WAM 也没有整体重构。

## 2. 按这个顺序打开文件

下列路径都从仓库根目录算起。每个关键文件开头先写“做什么”，函数注释接着写“输入、处理、输出、限制”。

| 顺序 | 文件 / 函数 | 读懂什么就可以继续 |
|---|---|---|
| ① | [tasks/registry.py](../drone_pipeline/tasks/registry.py) · `REGISTRY`、`VIDEO_ORDER` | 阶段名对应哪个函数；为什么先对齐、标注，最后导出切片 |
| ② | [manual.py](../drone_pipeline/workflows/web_video_to_dataset/manual.py) · `initialize`、`step` | 单步只做指定步骤；缺少上游直接报错，不偷偷跑整条线 |
| ③ | [workflow.py](../drone_pipeline/workflows/web_video_to_dataset/workflow.py) · `Workflow.operations`、`run_operation` | 算法怎样拿到上游结果；怎样记录状态、耗时、缓存和血缘 |
| ④ | [media_quality_filter](../drone_pipeline/tasks/processing/filter/media_quality_filter/__init__.py) · `quality` | 顺序解码，检查时间戳、模糊、亮度、冻结等；异常保留供复核 |
| ⑤ | [prepare_analysis](../drone_pipeline/tasks/processing/prepare_analysis/__init__.py) · `prepare_analysis`、`partition` | 镜头检测如何决定候选边界，长镜头怎样受时长上限约束 |
| ⑥ | [pose_align](../drone_pipeline/tasks/alignment/pose_align/__init__.py) / [pi3.py](../drone_pipeline/tasks/alignment/camera_pose_estimate/pi3.py) | 有源轨迹就核对帧索引；没有则调用估计模型，并保存实际帧映射 |
| ⑦ | [vlm_caption](../drone_pipeline/tasks/annotation/vlm_caption/__init__.py) · `OBSERVE`、`COMPARE`、`annotate` | 模型先独立看画面写一整段 Caption，再对照参考指令；两次结果分别保存 |
| ⑧ | [semantic_gate.py](../drone_pipeline/tasks/annotation/task_annotate/semantic_gate.py) · `assess` | 描述和结论矛盾、证据不足时为什么不能直接算“相符” |
| ⑨ | [fixed_clip](../drone_pipeline/tasks/segmentation/fixed_clip/__init__.py) · `segmentation` | 此时才导出 MP4，原帧号、PTS、Caption 和轨迹都要对应 |
| ⑩ | [media_bundle.py](../drone_pipeline/tasks/conversion/dataset_export/media_bundle.py) · `export_bundles` | 把视频、完整 Caption、轨迹及来源映射放进同一个可校验交接包 |
| ⑪ | [lineage/client.py](../common/lineage/client.py) · `Outbox` | 事件先存本地再发送；断网后补发事件，不重新计算视频 |
| ⑫ | [web/backend/collection.py](../web/backend/collection.py)、[review/service.py](../review/service.py) | 多数据集页面读取哪份冻结结果，单帧如何查回源文件 |

看完一条样本，再看 [batch.py](../drone_pipeline/workflows/web_video_to_dataset/batch.py)：它把同样的步骤依次用于多个数据集，不另写一份算法。数据准备在 [sample_sets.py](../drone_pipeline/tasks/acquisition/web_video_ingest/sample_sets.py)；生成端在 [nav_generation](../drone_pipeline/nav_generation/README.md)，通过生成清单交接给接入层。

## 3. 拿一条视频对照

假设输入是“绕过物体”：

1. **登记**：视频路径、SHA-256、生成来源和参考指令形成输入记录。指令表达希望它绕过，不代表画面真的绕过。
2. **预处理**：检查是否能解码、有无模糊或异常时间戳；用 SHA-256 和 pHash 找重复候选；镜头算法提出边界，再划定模型看的范围。这里只划范围。
3. **对齐**：无源轨迹时使用配置指定的 Pi3X 等模型估计相机运动。轨迹每个点要能找到对应原帧；它不是飞控真值。
4. **标注**：DeepSeek1017 根据抽帧直接输出完整一段描述。第二次才提供参考指令，检查是否支持“绕过”。语义冲突检查单独记录，不能改写观察来迎合指令。
5. **切分与发布**：按已标注范围导出视频，把同段的 Caption、轨迹和映射放在一起，冻结成复核包。人工未看过就保持待复核。
6. **回查**：页面选中某帧，沿帧映射找到原视频帧号、PTS，再找到文件哈希、生成记录、算子参数和模型版本。Marquez 展示阶段关系；逐帧细节存在文件清单里。

镜头检测当前可用 ContentDetector、AdaptiveDetector 和 ThresholdDetector，按配置选择。最新批次使用 AdaptiveDetector 加暗场淡入淡出检测。它们可能把遮挡、变暗认成镜头变化，所以输出仍叫“候选”。事件 / 原子动作切分未实现。

## 4. 容易看混的名称

| 代码里的名称 | 应该怎样理解 |
|---|---|
| `qwen` | 历史阶段键。实际模型看配置及响应元数据；本批使用共享 DeepSeek1017 |
| `vipe` | 历史轨迹阶段键。可选择 ViPE、Pi3、Pi3X；不能只看目录名推断模型 |
| `fixed_clip` | 兼容的实现目录名。实际范围由预处理和配置决定，并非统一每 N 帧硬切 |
| `analysis` / window | 模型分析范围，包含源帧和时间范围；此时还没有最终切片文件 |
| `Segment` | 对齐和标注后导出的片段，必须保留源帧映射 |
| `succeeded` | 这一步执行成功，不代表内容正确、人工审核通过或可训练 |
| Manifest | 带 ID、路径、参数、来源关系和哈希的清单，不是视频本体 |
| outbox | 本地待发送事件队列，保证故障恢复后还能补报；允许重放，不承诺消息只投递一次 |

## 5. 需要运行时，看脚本，不复制算法

| 想做什么 | 入口 |
|---|---|
| 准备不同来源样本 | `scripts/pipeline/prepare_samples.sh` |
| 初始化 / 跑一步 / 查状态或结果 | `scripts/pipeline/run_stage.sh` |
| 跑多个数据集并继续未完成项 | `scripts/pipeline/run_batch.sh` |
| 汇总实际数量、耗时和验收证据 | `scripts/reports/summarize_batch.sh` |
| 打开单批次结果 | `scripts/review/serve_results.sh` |
| 打开多个数据集的只读结果页 | `scripts/review/serve_collection.sh` |

完整调用示例在 [CAPTION_BATCH.md](CAPTION_BATCH.md)。先配置输入清单、模型位置和输出目录；密钥从环境变量取。改输入、模型、Prompt、参数或代码，应新建运行，不覆盖旧发布。GitHub 保存源码、示例和验证记录，视频、权重、密码与令牌留在部署环境。

想加一个算法时，只改对应职责目录，再在注册表和配置里接入。不要把算法塞进页面，也不要为了一个新数据集复制整条工作流。扩展约束见 [AGENTS.md](../AGENTS.md) 和 [当前代码框架](CURRENT_CODE_FRAMEWORK.md)。
