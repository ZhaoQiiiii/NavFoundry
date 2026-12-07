# 数据处理平台目标架构

ZeroFoundry 的首要目标是把开源航拍视频处理为 ZeroWAM 第一阶段所需的深度序列与 State–Goal 训练数据，并保留质量筛选和来源追溯。本文先定义用户输入与最小输出，再记录支撑该目标的平台架构。

**状态：平台目标架构尚未完成集成。** 新技术选型不代表当前仓库已完成集成，也不授权修改代码、安装组件或部署服务。当前视频主线见 [pipeline.md](pipeline.md)。

## 0. 核心目的与输入输出

训练样本由连续深度序列、当前 State 和未来 Goal 组成。当前以 ViPE 完整流程（包含内置 VDA）作为数据生成基线，先完成数据质量与标签合同验证，再发布训练数据。

### 0.1 用户输入

用户只需提供一段或多段航拍 RGB 视频；单段输入示例：

```text
input/
└── video_001.mp4
```

深度、相机轨迹和 State–Goal 由处理流程生成，不要求用户提供深度真值、相机位姿、IMU 或导航指令。系统记录视频来源、许可信息、原始时间戳和内容哈希，作为来源追溯信息；有独立真值的数据集用于验证模型与清洗规则。

目标处理链：视频质量检查与连续镜头切分 → ViPE 深度和相机轨迹估计 → 尺度、异常轨迹及深度质量检查 → State–Goal 派生与窗口筛选 → 最小候选数据导出 → 质量验收与训练发布。窗口不能跨转场、缺帧或轨迹失败边界，推理完成与训练质量合格分别记录。

### 0.2 清洗后的最小数据结构

每个通过筛选的连续片段只保存三个文件；同一视频可生成多个片段：

```text
dataset/
└── clip_001/
    ├── depth.npy       # 连续深度帧，每帧只存一次
    ├── samples.npz     # 训练窗口索引、时间戳及 State–Goal
    └── dataset.json    # 来源、坐标、单位、归一化和质量状态
```

| 文件或字段 | 形状 | 内容 |
| --- | --- | --- |
| `depth.npy` | `[T,96,160]`，float32 | 米制深度按 `clip(depth/20m,0,1)` 归一化；无效值保留为 NaN，不通过裁距伪装成合法值 |
| `samples.npz: frame_indices` | `[N,9]`，int64 | 每个窗口引用的九帧在 `depth.npy` 中的索引；窗口之间复用深度帧 |
| `samples.npz: timestamps` | `[N,9]` | 对应九帧的时间戳，单位秒 |
| `samples.npz: state_goal` | `[N,25]`，float32 | 当前 State 与未来 Goal 拼接的条件向量 |
| `dataset.json` | JSON | 应记录来源映射、数据版本、坐标系、单位、归一化、模型版本及质量/训练准入状态 |

`T` 为片段深度帧数，`N` 为保留的训练窗口数。加载时按索引组成深度批次 `[B,9,1,96,160]` 和条件批次 `[B,25]`，不将重叠窗口的深度重复落盘。原视频、完整轨迹、中间缓存、点云和评估报告由处理与追溯层管理；最小训练叶目录只保留上述三个文件，Caption 和专家动作不属于本目标的默认训练产物。

### 0.3 单个训练样本与标签约定

| 组成 | 单样本形状 | 约定 |
| --- | --- | --- |
| 深度序列 | `[9,1,96,160]` | 当前帧与未来八帧，每隔 0.2 秒取一帧，共覆盖 1.6 秒；按真实时间戳选择，不重复帧或跨镜头 |
| State | `[16]` | `p0(3), v0(3), a0(3), j0(3), q_wxyz(4)`；速度、加速度和 jerk 用当前及过去 0.5 秒相机轨迹拟合 |
| Goal | `[9]` | `pg(3), vg(3), ag(3)`；位置取 `t+1.6s` 的相机轨迹终点，终端条件约定 `vg=ag=0` |

局部原点 `p0=0`；运动导数和目标位置表达在当前 OpenCV 相机局部坐标系中，轴向为右、下、前。四元数采用 `wxyz`，表示相机到估计世界的旋转，不能当成真实无人机机体姿态。Goal 是从后续轨迹构造的回顾性终点，不代表拍摄者的原始导航任务目标。

当前相机代理标签保留 `state_kind=camera_proxy`、`goal_kind=hindsight_terminal` 和 `training_eligible=false`。深度、轨迹及窗口必须经过质量检查；被窗口引用的深度和条件应有限，严重尺度错误、异常轨迹及远距假近距不能仅凭文件结构正确就获准训练。正式训练前还需确认相机状态到 ZeroWAM 所需状态定义的适配。

独立模型评估和上述候选导出已完成，详见 [完整测试报告](reports/2026-12-06-zerowam-phase1-evaluation.md)；平台业务主线尚未完成该目标的集成。后文通用架构的接入优先级，以本节训练数据目标为准。

### 0.4 批次交付目录（managed dataset v1）

一次冻结批次交付为 `dataset_<id>/`，并列保存训练数据、阶段报告和人工复核资源：

```text
dataset_<id>/
├── manifest.json
├── training/
│   ├── dataset.json
│   └── clips/video_<source_sha256>/clip_<id>/
│       ├── depth.npy
│       ├── samples.npz
│       ├── trajectory.npz
│       └── color.npy              # 可选，默认关闭
├── reports/
│   ├── summary.json
│   ├── stages/*.json
│   └── evidence/video_<id>/<range_id>/
└── review/
    ├── index.html
    ├── assets/
    └── decisions.jsonl
```

- 根清单只记录 `training/dataset.json` 的摘要和 reports、review 静态文件；训练数组只由训练清单枚举，两级库存不重复。
- training 目录可独立复制读取；reports 覆盖全部输入（含 rejected/failed）；review 通过本机服务按需读取数组和证据，不依赖旧工作目录或绝对媒体路径。
- 人工意见只追加到 `review/decisions.jsonl`，不修改冻结文件或训练准入；`training_eligible` 始终为 false。
- 根清单分别记录 `artifact_complete`、`processing_complete` 和 `training_candidate_available`，避免把“文件完整”等同于“处理成功”或“可训练”。
- 旧候选包和旧复核页继续按原格式读取；新 profile 要求 ViPE `depth_pose`，不能从 pose-only 旧缓存补出深度。

## 1. 架构目标

- 支持按批次执行、阶段重试、断点恢复及结果追溯。
- 将工作流调度、数据计算、模型推理、文件存储和业务管理分开。
- 原始素材、模型响应和发布产物保留版本及完整性证据。
- 支持人工检查视频、轨迹、Caption、筛选意见和来源映射。
- 先验证单机闭环，再根据负载扩展到多台 CPU/GPU 机器。

本架构首先服务离线批处理，不包含实时机器人控制系统。处理完成、模型结论、人工复核和训练准入分别记录。

## 2. 核心技术选型

| 架构模块 | 技术选型 | 职责 |
| --- | --- | --- |
| 工作流调度与任务编排 | Apache Airflow | 批次触发、阶段依赖、重试、超时、并发限制与运行管理 |
| 分布式数据计算 | Apache Spark | 大批量数据转换、跨样本统计、数据集汇总及适合分区计算的作业 |
| 数据血缘协议 | OpenLineage | 统一描述 Dataset、Job、Run 及输入输出事件 |
| 数据血缘与运行元数据管理 | Marquez | 接收血缘事件，保存和查询数据依赖及运行历史 |
| 媒体与文件产物存储 | SeaweedFS，S3 API | 保存原视频、图片、轨迹、模型响应、Manifest 及发布包 |
| 系统及业务数据库 | PostgreSQL | 分别保存调度元数据、血缘元数据、业务索引和复核状态 |
| 容器化部署 | Docker + Docker Compose | 组织服务与运行环境，支持本地和单机部署验证 |

Spark 是目标架构中的分布式计算选型，按适用负载接入；不要求将所有 Python 算子改写为 Spark 作业。Airflow 管理任务依赖，Spark 管理计算作业内的分布式执行，两者分工不同。[Airflow 架构](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html)、[Spark 集群架构](https://spark.apache.org/docs/latest/cluster-overview.html)

## 3. 整体关系

```mermaid
flowchart TB
    UI[业务前端：pipelines/video2data/web/frontend] --> API[业务后端：pipelines/video2data/web/backend]
    API --> AF[Airflow：批次与阶段编排]
    AF --> CPU[CPU worker：视频处理算子]
    AF --> GPU[GPU worker：轨迹估计]
    AF --> SP[Spark：分布式批量计算]
    CPU --> VLM[VLM 推理服务]
    CPU <--> S3[SeaweedFS：文件与产物]
    GPU <--> S3
    SP <--> S3
    API --> PG[PostgreSQL：业务索引与复核状态]
    CPU --> PG
    GPU --> PG
    SP --> PG
    API --> S3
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

Airflow 负责安排各处理阶段、管理依赖、重试和并发。先以现有阶段入口封装任务，保持 `pipelines/video2data/` 的业务逻辑和输入输出合同。

任务之间传递 Run ID、Manifest URI、对象 URI、参数摘要等小型引用。视频、图片和大数组通过文件存储交接，不通过 Airflow XCom 传递二进制载荷。[Airflow 数据交接说明](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html)

任务粒度按阶段和有界样本分片确定，避免为每帧创建调度任务。Airflow 成功状态表示任务执行完成，样本合格与否由业务结果表达。

### 4.2 必须明确的执行环境

| 执行类型 | 处理内容 | 资源管理要求 |
| --- | --- | --- |
| CPU worker | 哈希、视频解码、画质、重复检测、镜头分析、视频切片 | 限制并发、CPU、内存和临时磁盘 |
| GPU worker | ViPE、Pi3、Pi3X 等相机轨迹估计 | 固定模型环境、权重版本，限制显存和模型并发 |
| VLM 服务调用任务 | Caption、参考要求比对及画面检查 | 请求限流、超时、配额、重试和响应留存 |
| Spark 作业 | 大批量元数据处理、关联分析、统计与数据汇总 | 规划 driver、executor、分区和集群资源 |

视频处理可包含 FFmpeg 子进程，模型推理可包含 GPU 进程或远端调用；应分别配置资源，不能因 Spark executor 数增加而无上限扩大模型请求。

### 4.3 Executor 与集群管理

- 单机验证可先使用 Airflow LocalExecutor。
- 若选择 CeleryExecutor，增加 Redis 或 RabbitMQ 等消息代理及相应配置。
- Spark 初期可评估 Standalone；若使用 Kubernetes 或其他集群管理器，另外定义对应部署方式。
- 当前仓库部分 ROS 分支使用 Ray。迁移期间可保留既有能力，后续依据负载决定归并方案，避免一项作业同时被多层系统重复调度。

消息代理和集群管理器属于执行方案的条件依赖，不是第一版必须同时引入的组件。[Airflow Executor](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/executor/)、[CeleryExecutor](https://airflow.apache.org/docs/apache-airflow-providers-celery/stable/celery_executor.html)

## 5. 模型服务

### 5.1 VLM

优先复用已找到的 ZeroPaw 共享 VLM 服务。已完成模型列表和鉴权检查；多帧图像、结构化输出、上下文容量及配额仍需真实请求验证。后续需要自建时，可评估 vLLM 等推理服务框架。[vLLM 多模态输入](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)

配置需记录 endpoint、模型名称、可核实的部署版本、抽帧策略、Prompt 版本和输出预算。密钥从运行环境或凭据管理机制获取，不写入受版本管理的配置和日志。

### 5.2 轨迹模型

ViPE、Pi3、Pi3X 使用独立的 GPU 环境或 worker，记录源码、权重和参数版本。SpatialVID 来源轨迹导入与模型重新估计分开记录，不能把“不适用”统计成实际推理成功。

模型响应、错误和证据帧持久化。重试前检查已有回执；对于外部服务，客户端重试不能自行保证请求仅执行一次，应使用服务支持的幂等键或请求身份，并记录无法确认的执行状态。

## 6. 文件存储与缓存

SeaweedFS 通过 S3 API 提供文件访问。部署设计需展开 Master、Volume Server、Filer、S3 网关和所选 Filer 元数据后端，并根据可靠性要求配置持久化及冗余。[SeaweedFS 部署说明](https://github.com/seaweedfs/seaweedfs/blob/master/note/slides/seaweedfs-production-setup.md)

建议按用途划分存储空间或前缀：

| 数据类别 | 示例 | 管理原则 |
| --- | --- | --- |
| 原始素材 | 视频、原始标注和来源轨迹 | 保留原始字节、来源、版本和哈希 |
| 中间产物 | 抽帧、质量指标、分析范围、模型响应 | 可追溯到输入及运行，配置保留周期 |
| 发布产物 | 切片、逐帧映射、Caption、Manifest | 版本化发布，避免覆盖已冻结结果 |
| worker 缓存 | 临时视频、解码文件、模型缓存 | 设置空间上限和回收策略，不能成为唯一产物副本 |

处理路径：下载需要的对象 → 本地工作目录执行 → 校验结果 → 上传对象 → 验证完整性 → 写入发布 Manifest 和完成标记。

完整性使用明确的 SHA-256 等内容摘要，不能默认将 S3 ETag 等同于文件哈希。对象上传完成不等于业务发布完成；失败重试和清理任务必须识别未完成产物。

**当前实现差距：** 现有对象存储适配主要支持 `file://` 和 `tos://`，还需增加通用 S3 适配。多个处理与预览模块依赖本地绝对路径，需引入对象引用与本地工作目录映射，不能仅替换存储地址。[现有存储实现](../pipelines/video2data/common/storage/objects.py)

## 7. 数据库与业务状态

建议使用不同数据库、账号和迁移机制隔离以下用途；第一版可共用 PostgreSQL 实例。

| 数据库用途 | 内容 |
| --- | --- |
| Airflow 元数据库 | 调度、DAG 和任务运行相关状态 |
| Marquez 元数据库 | Dataset、Job、Run 和血缘关系 |
| 业务数据库 | 样本索引、文件 URI、批次、质量结论、复核意见、发布版本 |
| SeaweedFS Filer 元数据 | 仅在选择 PostgreSQL 作为 Filer 后端时增加专用数据库 |

状态归属必须明确：

- Airflow 负责任务调度与执行状态。
- 业务数据库负责样本处置、人工意见和业务发布状态。
- Manifest 固定发布版本包含的文件、内容摘要及引用关系。
- Marquez 记录输入输出依赖和运行血缘，不承担全部业务数据库职责。

数据库提交与对象上传不存在天然的跨系统原子事务。通过明确的发布状态、完成标记、可重试操作及核对机制恢复中间失败，避免数据库已显示发布而文件尚未齐全。

Marquez 官方服务使用 PostgreSQL 保存其元数据；不将业务表直接混入 Marquez 管理的表结构。[Marquez 部署说明](https://marquezproject.ai/docs/deployment/)

## 8. 血缘与运行身份

沿用 OpenLineage 事件和 outbox 思路，定义 Airflow、Spark、Python 算子的上报边界。

- 区分工作流 Run、阶段 Run、样本尝试和模型请求 ID，并保留关联关系。
- 为相同输入、参数、代码和模型版本建立稳定处理身份，重试具有独立尝试记录。
- 固定 Dataset 命名与对象版本引用，避免本地临时路径变成永久数据身份。
- 事件先持久化，再发送；失败可补发，血缘不可用时不重新运行已完成模型。
- 明确每类事件由哪一层负责，避免 Airflow、Spark 和 Python 对同一运行重复上报。
- Airflow 调用 Spark 时建立父子 Run 关系，关联计算作业和外层任务。

官方 Airflow–Spark 集成支持注入父运行信息，可作为关联方案依据。[Airflow–Spark OpenLineage 集成](https://airflow.apache.org/docs/apache-airflow-providers-openlineage/stable/spark.html)

当前单机文件锁和本地 outbox 在跨机器执行时需要重新设计共享状态、任务领取与并发保护，不能直接视为分布式锁和共享事件队列。

## 9. 展示与人工复核

沿用现有前后端分工：

- `pipelines/video2data/web/frontend/`：视频、质量指标、轨迹、Caption、证据和人工复核页面。
- `pipelines/video2data/web/backend/`：业务 API、媒体访问、预览和报告导出。
- `pipelines/`：处理算法、结果合同、发布和回查业务。

业务页面读取 PostgreSQL 的索引和状态，并按授权访问对象存储中的媒体与结果。视频访问需要验证 Range 请求、对象访问策略及链接有效期。

三类界面分工：Airflow 看任务，Marquez 看血缘，业务页面看样本质量和复核。多人部署时补充统一访问入口、身份认证、权限控制和操作审计；不能默认沿用仅面向本机的访问假设。

## 10. 观测、备份与发布管理

| 能力 | 需要观测或管理的内容 |
| --- | --- |
| 指标监控 | CPU/GPU、显存、磁盘、吞吐、模型延迟、失败率、请求和任务积压 |
| 日志汇聚 | 按批次、阶段、样本、尝试和模型请求定位问题 |
| 告警 | 磁盘不足、持续失败、模型不可用、血缘积压和发布异常 |
| 备份恢复 | 数据库、对象数据、Filer 元数据及相互引用的恢复验证 |
| 版本管理 | 镜像、依赖、处理代码、模型权重、Prompt 和配置摘要 |
| 验收管理 | 文件与映射正确性、模型执行证据、血缘交付及人工复核分开验收 |

监控可评估 Prometheus 等组件，日志汇聚方案按部署规模确定。指标系统不能替代血缘数据库或人工复核记录。[Prometheus 官方说明](https://prometheus.io/docs/introduction/overview/)

Docker Compose 适合第一阶段单机闭环；跨机器资源调度、自动故障迁移和高可用需另行设计，不能由 Compose 配置文件自动获得。[Docker Compose 生产部署说明](https://docs.docker.com/compose/how-tos/production/)

## 11. 分阶段接入建议

以下是建议顺序，不是已执行的实施计划。

1. **保持现有处理线可验证。** 使用小样本确认真实模型、文件、映射、发布、血缘和网页展示闭环。
2. **建立对象存储和业务索引。** 增加 SeaweedFS S3 适配、本地缓存、业务 PostgreSQL 和版本化发布交接。
3. **接入 Airflow。** 封装现有阶段和批次入口，明确 Executor、资源池、重试、运行身份与幂等规则。
4. **接入适用的 Spark 作业。** 根据实际负载选择统计、转换及批量计算场景，明确集群资源和与 Airflow 的父子血缘。
5. **完善运维后扩展多机。** 加入监控、日志、备份恢复、访问控制及分布式状态管理。

第一版重点补齐 CPU/GPU worker、VLM 服务接入、业务数据库与 API、S3 适配、本地缓存和基本观测。消息代理、独立模型平台、额外集群管理设施根据执行方案和规模启用，不要求一次性全部部署。

## 12. 实施前待确定

- 首期是单机还是多机；CPU、GPU、磁盘和网络资源分别是多少。
- 每日新增视频量、总容量、平均时长及期望处理时效。
- VLM 使用共享接口还是本地部署，以及请求配额和成本上限。
- Airflow Executor、Spark 集群管理方式和 worker 环境分发方式。
- SeaweedFS 的副本、Filer 后端、容量水位和保留策略。
- 业务状态模型、任务领取、发布一致性及旧结果迁移范围。
- OpenLineage 上报粒度和各层 Run ID 的关联规则。
- 当前完整源码部署方式是否扩展为独立发行包或多服务镜像。

以上事项确定后，再编写具体实施计划、变更范围和验收命令；本文暂不触发实施。
