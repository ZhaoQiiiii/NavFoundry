# 按一个视频读懂代码

先打开 `core/stages/registry.py`。它只有一页，列出了当前四阶段、终态导出/验收的地址和顺序。接下来按下面的路线读，不用一开始看完整个仓库。

本批 200 条输入的来源和取样边界属于历史运行记录。这里讲的是后续运行可用的源码；已运行批次使用当时冻结的代码，补注释不会改写它的历史记录。

## 1. 先看整体关系

```mermaid
flowchart TD
    S[来源准备：视频 / 连续图像 / 生成清单] --> I[输入清单：路径、哈希、来源]
    I --> W[工作流：单步或批量启动，checkpoint]
    W --> R[register：核验并登记来源]
    R --> Q[quality：解码、PTS、画质指标]
    Q --> A[analysis：镜头候选与分析窗口]
    A --> V[vipe：估计相机轨迹、深度与内参]
    V --> E[export：sequence 包与来源级报告]
    E --> X[verify：当前 Run 与包回读验收]
    W -.每个实际阶段.-> L[OpenLineage 事件 → 本地 outbox → Marquez → PostgreSQL]
```

`core` 决定什么时候调用，`core/stages`、`core/export` 和 `core/verify` 做实际工作，`shared` 负责共用存储、合同、配置和血缘；导出包内的单文件页面只展示冻结结果与离线血缘。旧九阶段链、Qwen/Caption、切分/旧发布页面、当前 Run 网页查看器、生成/筛查/ROS 旁支已退出，Scene2Data 采集模块保持独立。

## 2. 按这个顺序打开文件

下列路径都从仓库根目录算起。每个关键文件开头先写“做什么”，函数注释接着写“输入、处理、输出、限制”。

| 顺序 | 文件 / 函数 | 读懂什么就可以继续 |
|---|---|---|
| ① | [core/stages/registry.py](../core/stages/registry.py) · `REGISTRY`、`VIDEO_ORDER` | 主链四阶段对应哪个函数；为什么 export 是终态操作 |
| ② | [core/pipeline/manual.py](../core/pipeline/manual.py) · `initialize`、`step` | 单步只做指定步骤；缺少上游直接报错，不偷偷跑整条线 |
| ③ | [core/pipeline/workflow.py](../core/pipeline/workflow.py) · `Workflow.operations`、`run_operation` | 算法怎样拿到上游结果；怎样记录状态、耗时、缓存和血缘 |
| ④ | [core/stages/quality/stage.py](../core/stages/quality/stage.py) · `quality` | 顺序解码，检查时间戳、模糊、亮度、冻结等；异常保留供复核 |
| ⑤ | [core/stages/analysis/stage.py](../core/stages/analysis/stage.py) · `prepare_analysis`、`partition` | 镜头检测如何决定候选边界，长镜头怎样受时长上限约束 |
| ⑥ | [core/stages/vipe/__init__.py](../core/stages/vipe/__init__.py) · `estimate`、`vipe_pose` | 固定调用 ViPE，保存深度/位姿、源帧映射和预测合同 |
| ⑦ | [core/export/sequence_bundle.py](../core/export/sequence_bundle.py) · `export_sequence_dataset` | 原子写 sequence 包、来源级报告、单文件复核页和根清单 |
| ⑧ | [core/export/snapshot.py](../core/export/snapshot.py) · `managed_run_snapshot` | 只从当前 Run 的 rows、预测产物和状态构造导出输入 |
| ⑨ | [core/verify/video.py](../core/verify/video.py) · `sequence_run_verification`、`independent_vipe_check` | 独立回读当前 Run 的 CPU 与 ViPE 证据，不照抄 succeeded 标记 |
| ⑩ | [core/verify/sequence_bundle.py](../core/verify/sequence_bundle.py) · `verify_sequence_dataset` | 包级哈希、清单、报告和 sequence 记录回读验收 |
| ⑪ | [shared/lineage/client.py](../shared/lineage/client.py) · `Outbox` | 事件先存本地再发送；断网后补发事件，不重新计算视频 |
| ⑫ | [core/export/review_page.py](../core/export/review_page.py) · `write_review_page` | 导出时如何把报告、缩略图、轨迹摘要、本地复核面板和离线血缘内嵌成单个 HTML |
| ⑬ | [shared/lineage/package.py](../shared/lineage/package.py) · `build_package_lineage`、`validate_package_lineage` | 离线血缘对象、阶段关系图与独立验收规则 |

看完一条样本，再看 [sample_sets.py](../core/stages/register/sources/sample_sets.py)：它把来源整理成统一输入清单，再交给 `register`。页面只消费当前 Run 记录或正式 sequence 包，不反向启动计算。

## 3. 拿一条视频对照

1. **登记**：视频路径、SHA-256、来源和 sidecar 形成输入记录，校验哈希并保留只读副本。
2. **质检**：检查是否能解码、帧数与 PTS、有无模糊/过暗/过曝/冻结/闪烁；只提示异常区间，不删帧。
3. **分析范围**：镜头算法提出候选边界，结合时间断点和最长时长划出分析窗口；这里只划范围，不生成切片。
4. **轨迹估计**：固定使用 ViPE 估计每个窗口的相机位姿、深度和内参，核对源帧索引与 PTS；窗口互不拼接，尺度未经实测标定。
5. **导出与验收**：把通过验证的连续范围写成 `dataset_<id>/video_<sha>/sequence_<id>/`，独立回读哈希、数组与记录；包根生成唯一自包含 `index.html` 和 `lineage.json`，复核意见保存在浏览器本地并可导出 JSON，离线血缘与关系图随包交付。
6. **回查**：单文件页面只读内嵌的首/中/末帧缩略图、报告、序列记录、轨迹摘要以及执行血缘/Marquez 离线关系；逐帧细节仍保存在 `depth.npy`、`timestamps.npy`、`trajectory.npz` 等文件中。

镜头检测当前可用 ContentDetector、AdaptiveDetector 和 ThresholdDetector，按配置选择。它们可能把遮挡、变暗认成镜头变化，所以输出仍叫“候选”。事件 / 原子动作切分未实现。

## 4. 容易看混的名称

| 代码里的名称 | 应该怎样理解 |
|---|---|
| `vipe` | 阶段键；固定使用 ViPE 估计位姿/深度/内参 |
| `analysis` / window | 模型分析范围，包含源帧和时间范围；不是最终 sequence |
| `sequence` | 从连续可用范围导出的数据单元，保留源帧映射、PTS 与坐标域 |
| `succeeded` | 这一步执行成功，不代表内容正确、人工审核通过或可训练 |
| Manifest | 带 ID、路径、参数、来源关系和哈希的清单，不是视频本体 |
| outbox | 本地待发送事件队列，保证故障恢复后还能补报；允许重放，不承诺消息只投递一次 |

## 5. 需要运行时，看脚本，不复制算法

| 想做什么 | 入口 |
|---|---|
| 准备不同来源样本 | `pipelines/video2data/scripts/entrypoints/prepare_samples.sh` |
| 初始化 / 跑一步 / 查状态或结果 | `pipelines/video2data/scripts/entrypoints/run_stage.sh` |
| 跑一条视频的完整主链 | `pipelines/video2data/scripts/entrypoints/run_video_dataset.py` |
| 只导出已有运行的 sequence 数据集 | `pipelines/video2data/scripts/entrypoints/export_managed_dataset.py` |
| 复核正式 sequence dataset 与离线血缘 | 用浏览器直接打开 `dataset_<id>/index.html`，机器可读血缘见 `lineage.json` |

完整调用示例见 [Video2Data README](../README.md) 和 [序列数据集格式](../../../docs/data_sequence_format.md)。先配置输入清单、模型位置和输出目录；密钥从环境变量取。改输入、模型、Prompt、参数或代码，应新建运行，不覆盖旧发布。GitHub 保存源码、示例和验证记录，视频、权重、密码与令牌留在部署环境。

想加一个算法时，只改 `core/stages/` 对应职责目录并在 `core/stages/registry.py` 登记，同时更新配置；不要把算法塞进页面，也不要为了一个新数据集复制整条工作流。扩展约束见 [当前代码框架](current_code_framework.md)。
