# video2data 目标架构设计

本文描述 `pipelines/video2data` 的目标架构：把航拍 RGB 视频处理为连续深度序列数据集，并保留质量筛选、人工复核和来源追溯。输入是视频和输入清单；输出是 sequence 数据集、质检报告、复核资源和运行血缘。

本文是目标架构，不代表这些组件已经完成集成。当前单机主链见 [pipeline.md](pipeline.md)；分布式执行边界和验收顺序见 [distributed.md](distributed.md)。

## 落地分层：首版与目标态

本文同时描述首版闭环和目标架构，两者不能混为一谈。首版不要求把 Airflow、Spark、SeaweedFS 和 Marquez 全部部署齐。

### 首版最小闭环

```text
batch.py / CLI
  → register
  → quality（CPU）
  → analysis
  → vipe（GPU）
  → export
  → 本地文件系统
```

首版不执行 `duplicates`；需要查重时由外部批次工具处理。`caption`、`semantic_gate`、`segments` 已从 managed 主链删除。

### 目标架构

```text
Airflow：批次与阶段编排
  → Spark：quality / 统计
  → GPU worker：vipe
  → CPU worker：register / analysis / export
  → SeaweedFS：持久产物
  → PostgreSQL：业务索引
  → OpenLineage / Marquez：血缘
```

### 边界约定

- **目标态中 Airflow 是唯一调度器。** 首版继续用 `batch.py` / CLI；接入 Airflow 后，它们退化为执行适配器，不维护第二套批次状态。
- **`quality` 只有一套算子实现。** 单机用 CPU runner，批处理用 Spark runner；两者输入输出合同一致。
- **本地 outbox 只做传输缓冲。** Marquez 是血缘查询视图，业务状态以 PostgreSQL 为准；本地 `stage_history` 不成为第三份真相。
- **引入 PostgreSQL 时，首版使用一个实例。** Airflow、Marquez 和业务表按 schema/database 隔离，不部署三套实例。
- **`duplicates` 已从 managed 主链删除。** 需要查重时由外部批次工具或后续独立作业处理，不进入 `data_complete` 判定。
- **SeaweedFS 是第二阶段持久层。** 首版继续本地文件；worker 本地目录只做缓存，不能成为唯一副本。

## 0. 目标与输入输出

### 0.1 输入

用户提供一段或多段航拍 RGB 视频。深度、相机轨迹和相机内参由处理流程生成，不要求用户提供深度真值、相机位姿、IMU 或导航指令。

```text
input/
└── video_001.mp4
```

系统记录视频来源、许可信息、原始时间戳和内容哈希。视频路径可以变化，但同一内容的 SHA-256 保持为数据身份的一部分。

### 0.2 输出

一个冻结批次输出为 `dataset_<id>/`。包根提供全视频总览和跨视频报告；每个来源保存自己的报告、复核页和连续序列。

```text
dataset_<id>/
├── index.html
├── manifest.json
├── dataset.json
├── assets/
│   ├── dataset_index.js
│   ├── dataset_review.js
│   └── dataset_review.css
├── reports/
│   ├── summary.json
│   └── duplicates.json
└── video_<source_sha256>/
    ├── source.json
    ├── reports/
    │   ├── summary.json
    │   ├── stages/*.json
    │   └── evidence/<range_id>/
    ├── review/
    │   ├── index.html
    │   └── decisions.jsonl
    └── sequence_<id>/
        ├── depth.npy
        ├── trajectory.npz
        ├── timestamps.npy
        ├── meta.json
        ├── record.json
        └── rgb.npy              # 可选，record_color=true
```

`sequence_<id>` 是一段连续可用序列，不是训练 sample。缺失源帧、时间断点、模型失败和非有限位姿会把序列拆开；不同分析窗口或坐标域不会合并。训练窗口、State–Goal 和动作拟合属于下游训练流程，不在 `video2data` 内生成。

包级 `training_eligible=false`。`record.status=ok` 只表示序列文件完整，不代表训练准入。`manifest.json` 分别记录 `artifact_complete`、`processing_complete` 和 `sequence_available`，避免把“文件完整”等同于“处理成功”或“可训练”。`reports/duplicates.json` 只作为空的 `not_executed` 兼容报告保留，不再表示执行过重复检测。

### 0.3 阶段与最小主链

`video2data` 的默认产出是 sequence，因此主链必须执行：

```text
register → quality → analysis → vipe → export
```

- `register`：登记输入、校验路径和 SHA-256。
- `quality`：解码、帧数、PTS、模糊、过暗、过曝、冻结和闪烁检查。
- `analysis`：按镜头变化和时间边界划分分析窗口。
- `vipe`：估计深度、相机轨迹和内参。
- `export`：组装并校验 `sequence` 数据集包。

批次级和可选阶段：

- `caption`、`semantic_gate`、`segments`：已从 managed 主链删除。
- `publish`：不保留，由 `export_sequence_dataset` 和数据集索引替代。

## 1. 架构目标

- 支持按批次执行、阶段重试、断点恢复和结果追溯。
- 把工作流调度、CPU 清洗、GPU 推理、文件存储和业务状态分开。
- 原始视频、模型响应和导出产物保留版本、哈希和来源证据。
- 支持人工检查视频、深度、轨迹、筛选意见和来源映射。
- 先验证单机闭环，再按负载扩展到多台 CPU/GPU 机器。

本架构首先服务离线批处理，不包含实时机器人控制。处理完成、模型结论、人工复核和训练准入分别记录。

## 2. 核心技术选型

| 架构模块 | 技术选型 | 在 video2data 中的职责 |
| --- | --- | --- |
| 工作流调度 | Apache Airflow | 批次触发、阶段依赖、重试、超时、并发限制和运行管理 |
| 分布式 CPU 清洗 | Apache Spark | 按视频并行 `quality`、统计和批次汇总 |
| GPU 推理 | ViPE worker | 按视频或分析窗口执行深度和相机轨迹估计 |
| 数据血缘协议 | OpenLineage | 描述 Dataset、Job、Run 及输入输出事件 |
| 血缘与运行元数据 | Marquez | 保存和查询数据依赖及运行历史 |
| 媒体与产物存储 | SeaweedFS，S3 API | 保存原视频、帧、深度、轨迹、模型响应、Manifest 和导出包 |
| 业务数据库 | PostgreSQL | 样本索引、文件 URI、批次、质量结论、复核意见和发布版本 |
| 容器化部署 | Docker + Docker Compose | 组织服务与运行环境，支持单机和多机部署验证 |

表中是目标选型，不是首版必须全部部署的组件。首版按“落地分层”中的最小闭环执行；Airflow、Spark、SeaweedFS 和 Marquez 按第 11 节逐层接入。

Spark 不承担 GPU 模型推理。ViPE 由独立 worker 执行，Spark executor 数量增加时不能无上限扩大模型请求。

## 3. 整体关系

```mermaid
flowchart TB
    UI[业务前端：core/web/frontend] --> API[业务后端：core/web/backend]
    API --> AF[Airflow：批次与阶段编排]
    AF --> CPU[CPU worker：register / analysis / export]
    AF --> SP[Spark：quality / 统计]
    AF --> GPU[GPU worker：vipe]
    CPU <--> S3[SeaweedFS：视频与产物]
    GPU <--> S3
    SP <--> S3
    API --> PG[PostgreSQL：业务索引与复核状态]
    CPU --> PG
    GPU --> PG
    SP --> PG
    AF -.运行事件.-> OL[OpenLineage]
    CPU -.处理事件.-> OL
    GPU -.处理事件.-> OL
    SP -.计算事件.-> OL
    OL --> MQ[Marquez：血缘服务]
    MQ --> MPG[PostgreSQL：Marquez 专用库]
    AF --> APG[PostgreSQL：Airflow 专用库]
```

图中数据库表示逻辑隔离，不要求第一版部署多个 PostgreSQL 实例。OpenLineage 节点表示事件规范与客户端集成，不是额外需要部署的独立服务。

## 4. 工作流和任务执行

### 4.1 Airflow 的职责

Airflow 负责安排阶段、管理依赖、重试和并发。任务先封装现有阶段入口，保持 `pipelines/video2data/` 的业务逻辑和输入输出合同。

任务之间只传递 Run ID、Manifest URI、对象 URI、参数摘要等小型引用。视频、图片和大数组通过文件存储交接，不通过 Airflow XCom 传递二进制载荷。

任务粒度按“阶段 + 有界样本分片”确定，不为每帧创建调度任务。Airflow 成功状态表示任务执行完成，样本合格与否由业务结果表达。

### 4.2 阶段执行边界

| 阶段 | 执行位置 | 是否必需 | 说明 |
| --- | --- | --- | --- |
| `register` | CPU worker / 输入适配 | ✅ | 校验输入清单、路径、sidecar 和 SHA-256，生成来源记录 |
| `quality` | CPU worker / Spark executor | ✅ | 共用同一算子实现；单机走 CPU，批处理走 Spark，按视频分区 |
| `analysis` | CPU worker | ✅ | 运行镜头检测和时间边界分析，只写范围 |
| `vipe` | GPU worker | ✅ | 执行 ViPE，输出 depth、trajectory 和 intrinsics |
| `export` | CPU worker / driver | ✅ | 组装、校验并原子发布 sequence 包 |
| `publish` | 不保留 | ❌ | 由 `export_sequence_dataset` 和索引替代 |

首版 Spark 只并行 `quality`。`analysis`、`vipe` 和 `export` 走现有按视频工作流；后续需要按窗口并行时，另设 GPU worker 池。

### 4.3 完成判定

完成判定只保留训练数据口径：

```text
data_complete
  = register + quality + analysis + vipe + export
```

`data_complete=true` 即表示 sequence 数据已生成；人工复核读取报告和序列页，不生成额外阶段。

## 5. 模型服务

### 5.1 ViPE

ViPE 使用独立 GPU 环境或 worker，记录源码、权重、参数和运行版本。一个视频可以按分析窗口拆成多个推理任务，但不同窗口的坐标系不能合并。

模型响应、错误和证据帧持久化。重试前检查已有回执；已完成的窗口不重复推理。

## 6. 文件存储与缓存

SeaweedFS 通过 S3 API 提供文件访问。按用途划分前缀：

| 数据类别 | 示例 | 管理原则 |
| --- | --- | --- |
| 原始素材 | 视频、sidecar、来源许可 | 保留原始字节、来源和哈希 |
| 中间产物 | 抽帧、质量指标、分析范围、模型响应 | 可追溯到输入和运行，按周期清理 |
| 导出产物 | sequence 包、报告、复核页、Manifest | 版本化，不覆盖已冻结结果 |
| worker 缓存 | 临时视频、解码文件、模型缓存 | 设置空间上限，不能成为唯一副本 |

处理路径：下载需要的对象 → 本地工作目录执行 → 校验结果 → 上传对象 → 验证完整性 → 写 Manifest 和完成标记。

完整性使用 SHA-256，不能用 S3 ETag 代替。对象上传完成不等于业务发布完成；失败重试和清理任务必须识别未完成产物。

**当前实现差距：** 现有对象存储适配主要支持 `file://` 和 `tos://`，还需增加通用 S3 适配。多个处理和预览模块依赖本地绝对路径，需要引入对象引用与本地工作目录映射，不能只替换存储地址。[现有存储实现](../pipelines/video2data/shared/storage/objects.py)

## 7. 数据库与业务状态

建议使用不同数据库、账号和迁移机制隔离以下用途；第一版可共用 PostgreSQL 实例。

| 数据库用途 | 内容 |
| --- | --- |
| Airflow 元数据库 | 调度、DAG 和任务运行状态 |
| Marquez 元数据库 | Dataset、Job、Run 和血缘关系 |
| 业务数据库 | 样本索引、文件 URI、批次、质量结论、复核意见和发布版本 |
| SeaweedFS Filer 元数据 | 仅在选择 PostgreSQL 作为 Filer 后端时增加 |

状态归属：

- Airflow 负责任务调度与执行状态。
- 业务数据库负责样本处置、人工意见和业务发布状态。
- Manifest 固定发布版本包含的文件、内容摘要和引用关系。
- Marquez 记录输入输出依赖和运行血缘，不承担全部业务数据库职责。

数据库提交和对象上传没有天然的跨系统原子事务。通过明确的发布状态、完成标记、可重试操作和核对机制恢复中间失败，避免数据库显示已发布而文件尚未齐全。

## 8. 血缘与运行身份

沿用 OpenLineage 事件和 outbox 思路，定义 Airflow、Spark、Python 算子和 GPU worker 的上报边界。

- 区分工作流 Run、阶段 Run、样本尝试和模型请求 ID，并保留关联关系。
- 为相同输入、参数、代码和模型版本建立稳定处理身份；重试有独立尝试记录。
- 固定 Dataset 命名和对象版本引用，避免本地临时路径变成永久身份。
- 事件先持久化，再发送；发送失败可补发，血缘不可用时不重新运行已完成模型。
- 明确每类事件由哪一层负责，避免 Airflow、Spark 和 Python 对同一运行重复上报。
- Airflow 调用 Spark 时建立父子 Run 关系，关联计算作业和外层任务。

当前单机文件锁和本地 outbox 在跨机器执行时需要重新设计共享状态、任务领取和并发保护，不能直接当作分布式锁和共享事件队列。

## 9. 展示与人工复核

沿用现有前后端分工：

- `pipelines/video2data/core/web/frontend/`：视频、质量指标、轨迹、证据和人工复核页面。
- `pipelines/video2data/core/web/backend/`：业务 API、媒体访问、预览和报告导出。
- `pipelines/video2data/`：处理算法、结果合同、导出和回查业务。

业务页面读取 PostgreSQL 的索引和状态，并按授权访问对象存储中的媒体与结果。视频访问需要验证 Range 请求、对象访问策略和链接有效期。

三类界面分工：Airflow 看任务，Marquez 看血缘，业务页面看样本质量和人工复核。多人部署时补充统一访问入口、身份认证、权限控制和操作审计。

## 10. 观测、备份与发布管理

| 能力 | 需要观测或管理的内容 |
| --- | --- |
| 指标监控 | CPU、GPU、显存、磁盘、吞吐、模型延迟、失败率和任务积压 |
| 日志汇聚 | 按批次、阶段、样本、尝试和模型请求定位问题 |
| 告警 | 磁盘不足、持续失败、模型不可用、血缘积压和发布异常 |
| 备份恢复 | 数据库、对象数据、Filer 元数据和相互引用的恢复验证 |
| 版本管理 | 镜像、依赖、处理代码、模型权重、Prompt 和配置摘要 |
| 验收管理 | 文件与映射正确性、模型执行证据、血缘交付和人工复核分开验收 |

监控可评估 Prometheus 等组件，日志汇聚方案按部署规模确定。指标系统不能替代血缘数据库或人工复核记录。

Docker Compose 适合第一阶段单机闭环；跨机器资源调度、自动故障迁移和高可用需另行设计，不能由 Compose 配置自动获得。

## 11. 分阶段接入建议

以下是建议顺序，不是已执行的实施计划。首版只实现单机最小闭环；每接入一层新组件，都必须保持现有 CLI 和 stage 入口可以独立运行，避免目标架构成为首版验收条件。

1. **保持现有单机处理线可验证。** 使用小样本确认真实模型、文件、映射、导出、血缘和网页展示闭环。
2. **建立对象存储和业务索引。** 增加 SeaweedFS S3 适配、本地缓存、业务 PostgreSQL 和版本化导出交接。
3. **接入 Airflow。** 封装现有阶段和批次入口，明确 Executor、资源池、重试、运行身份和幂等规则。
4. **接入 Spark。** 先并行 `quality`，再接入批次统计；明确集群资源及与 Airflow 的父子血缘。
5. **完善运维后扩展多机。** 加入监控、日志、备份恢复、访问控制和分布式状态管理。

第一版重点补齐 CPU/GPU worker、业务数据库与 API、S3 适配、本地缓存和基本观测。消息代理、独立模型平台和额外集群管理设施根据实际规模启用，不要求一次性全部部署。

## 12. 实施前待确定

- 首期是单机还是多机；CPU、GPU、磁盘和网络资源分别是多少。
- 每日新增视频量、总容量、平均时长和期望处理时效。
- Airflow Executor、Spark 集群管理方式和 worker 环境分发方式。
- SeaweedFS 的副本、Filer 后端、容量水位和保留策略。
- 业务状态模型、任务领取、发布一致性和旧结果迁移范围。
- OpenLineage 上报粒度及 Airflow、Spark、Python 和 GPU worker 的 Run ID 关联规则。
- 当前完整源码部署方式是否扩展为独立发行包或多服务镜像。

以上事项确定后，再编写具体实施计划、变更范围和验收命令；本文暂不触发实施。
