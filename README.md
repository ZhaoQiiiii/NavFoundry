# ZeroFoundry 无人机数据管线

面向无人机视频与导航数据的数据处理仓库，包含两个相互独立、不共享 Python 环境、镜像和配置目录的模块：

- **Scene2Data**：把 3DGS 重建场景转换为导航采集数据，驱动 SUPER 规划器与 RoboKit 渲染器在容器中采集样本。
- **Video2Data**：视频清洗、生成与筛查流水线，覆盖接入、预处理、对齐、标注、切分和发布。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| `pipelines/scene2data/` | 场景数据采集模块（独立 `.venv`、镜像与配置） |
| `pipelines/video2data/` | 视频清洗与生成流水线（Python 包、页面与脚本） |
| `docker/` | Scene2Data 采集、渲染与预处理镜像的 Dockerfile |

两个模块的入口分别位于各自 `scripts/` 目录，互不依赖。

## Scene2Data

将重建后的 3DGS 场景（`3dgs.ply`）预处理成导航地图，在采集容器中运行 `roscore`、SUPER 规划器和 perfect_drone 仿真，由 RoboKit 渲染服务渲染 RGB / 深度 / LiDAR 数据，最终归档为导航采集样本。`collection.rviz: true` 使用宿主机上的 host-network RViz sidecar，采集容器保持无头。

| 阶段 | 做什么 | 产物 |
| --- | --- | --- |
| 预处理 | 解压压缩 PLY、去噪、体素化 | `mesh_surface.pcd`、`3dgs.collision.glb` |
| 采集 | 主容器 + RoboKit 渲染服务，逐任务组驱动仿真 | RGB、深度、点云、里程计与目标轨迹 |
| 归档 | 按任务组整理到 staging / ready | `pipelines/scene2data/data/` |

入口脚本（均在 `pipelines/scene2data/scripts/`）：

| 入口 | 做什么 |
| --- | --- |
| `setup.sh` | 构建 `zero-foundry:scene2data`、`robokit:latest`、`splat-transform:latest` |
| `build.sh` | 在采集容器内编译 SUPER 工作区 |
| `collect.sh` | 按 YAML `collection.mode` 采集单场景或整个数据集 |

首次使用先构建镜像并编译工作区：

```bash
bash pipelines/scene2data/scripts/setup.sh all
bash pipelines/scene2data/scripts/build.sh
bash pipelines/scene2data/scripts/collect.sh --config pipelines/scene2data/configs/base.yaml
```

配置入口是 `pipelines/scene2data/configs/base.yaml`。采集会删除并重建同名容器，正在运行的任务会被终止。完整说明见 [pipelines/scene2data/README.md](pipelines/scene2data/README.md)。

## Video2Data

将不同来源的原始视频登记、检查、对齐、标注和切分，输出可查看、可复核、可追溯的结果。目前包含三条主要流程：**已有视频处理**、**生成视频与数据增强**、**ROS bag 点云转 BEV**。视频主线已有小样本运行记录；最终发布的是复核包，还不是已经通过训练验收的数据集。

### 整体流程

```mermaid
flowchart LR
    A[原始视频 / 数据集] --> B[来源登记]
    B --> C[预处理：画质检查 / 去重 / 镜头检测]
    C --> D[轨迹对齐：来源轨迹或模型估计]
    D --> E[描述标注 / 内容筛查]
    E --> F[导出视频片段]
    F --> G[冻结复核包]
    G --> H[人工复核 / 独立验收]
    I[参考素材 + Prompt] --> J[生成 / 数据增强]
    J --> B
    K[ROS bag] --> L[点云解析 → BEV]
    L --> M[独立验收]
```

视频处理顺序是 **接入 → 预处理 → 对齐 → 标注 → 切分 → 发布**。预处理中的镜头检测只记录分析范围，不导出视频片段；正式切分在对齐和标注后进行。ROS 分支独立处理，不套用视频顺序。

### 视频处理主线

| 阶段 | 做什么 | 主要输出 |
| --- | --- | --- |
| 接入登记 `register` | 校验文件哈希，保留来源信息 | Asset、来源记录 |
| 画质检查 `quality` | 检查解码、时间戳、模糊、亮暗和画面冻结等 | 逐帧指标、质量结果 |
| 重复检测 `duplicates` | 用文件哈希和画面 pHash 找重复候选 | 候选配对；不删除原件 |
| 镜头检测 `analysis` | 用 PySceneDetect 检测画面变化，结合时间断点划分析范围 | 起止帧、时间和边界证据 |
| 轨迹对齐 `vipe` | 固定使用 ViPE 估计相机轨迹 | 轨迹、帧映射、坐标与尺度说明 |
| 描述与筛查 `caption` / `semantic_gate` | 生成完整 Caption，检查内容和证据是否一致；模型配置仍为 `models.qwen` | 模型原回答、描述、证据和筛查意见 |
| 视频切分 `segments` | 根据已标注的分析范围导出片段 | MP4、逐帧映射、标注与轨迹引用 |
| 冻结发布 `publish` | 固定本次结果和文件哈希 | 版本化复核包、Manifest |
| 复核与验收 `review` / `verify` | 查看视频和模型结果，回查源文件、映射和血缘 | 人工意见、验收报告 |

`vipe` 是保留的历史阶段名，当前固定使用 ViPE；`caption` 是阶段名，模型配置仍是 `models.qwen`，实际模型以运行配置和回执为准。估计轨迹不自动等同于真实飞控动作。

### 其他流程

- **生成与增强**：接入已有生成视频，或通过参考素材和 Prompt 生成变化版本；保留模型、参数、任务回执及来源。生成完成后仍需质量检查和复核。参见 [生成端说明](pipelines/video2data/nav_generation/README.md)、[素材变化工作流](pipelines/video2data/handbook/ASSET_VARIATIONS.md)和[视频换景操作页](pipelines/video2data/handbook/BACKGROUND_STUDIO.md)。
- **生成视频筛查**：提供画面异常、Prompt 一致性、连续帧复查和人标对照等实验入口。不同实验的模型、抽帧和规则不同，应按各自结果比较。参见 [当前代码框架](pipelines/video2data/handbook/CURRENT_CODE_FRAMEWORK.md)和[五路专项检查](pipelines/video2data/handbook/BADCASE_SPECIALISTS.md)。
- **ROS bag → BEV**：解析 PointCloud2，生成俯视栅格、图片和源消息映射，并独立验收。参见[视频清洗流程](docs/pipeline.md)。
- **血缘与回查**：处理事件经 OpenLineage outbox 发送至 Marquez；PostgreSQL 保存血缘服务元数据，视频和帧映射仍保存在文件产物中。

### 代码目录

```text
pipelines/video2data/
  common/                     共享合同、文件、模型接口、存储和血缘
    contracts/                输入输出与运行状态
    inference/                模型客户端
    lineage/                  OpenLineage 事件、补发与查询
    storage/                  哈希、原子写入与存储接口
  core/                       BaseTask / BaseWorkflow 兼容入口
  configs/                    来源、任务、工作流配置
  schemas/                    Asset / Episode / Segment / Dataset / Generation 清单
  framework/                  统一入口与工作流选择
  nav_generation/             生成任务、Prompt 和生成结果交接
  multisource/                不同数据来源的适配
  workflows/                  视频、生成视频、ROS 三条流程的编排
  tasks/                      按职责组织的处理算子
    acquisition/              数据接入与登记
    processing/               质量、去重、分析范围和证据准备
    alignment/                来源轨迹对齐和相机轨迹估计
    annotation/               Caption、内容与画面检查
    segmentation/             标注后的视频片段导出
    conversion/               复核包导出、点云转 BEV
    evaluation/               统计、对照与验收
  deploy/                     环境与模型服务部署辅助
  handbook/                   使用、实验和交接说明
  scripts/                    各阶段和批次的启动脚本
  tests/                      测试
  web/                        页面、展示 API 与复核服务
    backend/                  HTTP 服务、展示接口和报告导出
    frontend/                 HTML 页面和 JS/CSS
```

`tasks` 放处理逻辑，`workflows` 决定调用顺序，`pipelines/video2data/web/backend/` 服务与 `pipelines/video2data/web/frontend/` 页面展示已有结果。发布包读取、来源回查及复核业务保留在 `pipelines/video2data/publication.py`，处理主线不依赖网页后端即可导入运行；入口、路由和部署方式见 [web/README.md](pipelines/video2data/web/README.md)。具体阶段注册与执行顺序见 [registry.py](pipelines/video2data/tasks/registry.py)。

### 开始使用

接手上传视频、换背景与天气的完整项目，先看[视频换景项目交接](pipelines/video2data/handbook/BACKGROUND_STUDIO_HANDOFF.md)：部署、配置、代码修改位置和验收步骤均在其中。

#### 环境准备

使用 **Python 3.10 或以上**。视频处理需要系统安装 `ffmpeg` 和 `ffprobe`；轨迹估计、模型标注和血缘查询还需要对应的模型服务、GPU 或 Marquez 环境，按实际流程配置。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r pipelines/video2data/requirements.txt
```

这里安装的是管线 CPU 依赖，不包含完整的 ViPE 模型权重和 GPU 运行环境。模型凭据放在运行环境中，不写入仓库或配置样例。

#### 先检查代码和入口

在仓库根目录执行：

```bash
PYTHONPATH=pipelines:. python -m video2data.framework operators
bash pipelines/video2data/scripts/pipeline/run_stage.sh --help
bash pipelines/video2data/scripts/pipeline/run_batch.sh --help
```

`operators` 列出已注册算子；命令可执行不代表模型服务可用，也不代表数据已通过训练验收。

#### 按步骤处理视频

准备好自己的输入配置后，在项目环境里执行。`batch.local.json` 是自行准备的配置文件，`RUN_ID` 替换为初始化返回的运行编号。

```bash
PYTHONPATH=pipelines:. python -m video2data.workflows.web_video_to_dataset init --config batch.local.json
PYTHONPATH=pipelines:. python -m video2data.workflows.web_video_to_dataset stages --config batch.local.json --run-id RUN_ID
PYTHONPATH=pipelines:. python -m video2data.workflows.web_video_to_dataset step --config batch.local.json --run-id RUN_ID --stage register
PYTHONPATH=pipelines:. python -m video2data.workflows.web_video_to_dataset step --config batch.local.json --run-id RUN_ID --stage quality
PYTHONPATH=pipelines:. python -m video2data.workflows.web_video_to_dataset result --config batch.local.json --run-id RUN_ID --stage quality
```

`init` 冻结输入和配置；`step` 只运行指定阶段；`stages` 和 `result` 查看已有状态。后续步骤、依赖、恢复及结果页面见[单步处理说明](pipelines/video2data/handbook/MANUAL_STAGES.md)。批量处理入口见 [pipelines/video2data/scripts/pipeline/run_batch.sh](pipelines/video2data/scripts/pipeline/run_batch.sh)。

已有结果可通过 `pipelines/video2data/web/frontend/pages/` 中的页面和 `pipelines/video2data/web/backend/` 服务查看，但**页面代码不包含历史视频和实验结果**；需要指向相应的已发布数据目录。数据、模型权重和凭据不随仓库提供。

### 结果与当前边界

- 复核包可包含视频、Caption、轨迹引用、源帧和时间映射、Manifest 与人工意见；不同样本缺少的字段会单独记录。
- 已有视频与 ROS 小样本处理、文件回读和指定血缘 Run 的验收记录，见[验证记录](pipelines/video2data/handbook/VALIDATION.md)。这些记录不代表所有数据源或当前环境均已验收。
- 事件／动作切分、真实控制量对齐、RGB—LiDAR—IMU 精确同步仍待补齐。
- Terra 直接看帧的历史复看包含会话和仓库外脚本，目前没有等价的一键自动运行器；不能把其他 Terra 实验当作同一版本。
- 训练准入、训练格式导出及实际训练读取仍需按目标训练流程验收。模型结果和人工结论分开保存；证据不足时不应当作正常或已确认异常。

### 更多文档

- [中文代码阅读路线](pipelines/video2data/handbook/READ_CODE.md)
- [当前代码框架与实验入口](pipelines/video2data/handbook/CURRENT_CODE_FRAMEWORK.md)
- [视频主线单步操作](pipelines/video2data/handbook/MANUAL_STAGES.md)
- [多来源样本与 Caption 批次](pipelines/video2data/handbook/CAPTION_BATCH.md)
- [生成视频画面筛查](pipelines/video2data/handbook/GENERATED_VIDEO_AUDIT.md)
- [阶段耗时和血缘展示](pipelines/video2data/handbook/TIMING.md)
