# ZeroFoundry 无人机数据管线

面向无人机视频与导航数据的数据处理仓库，包含两个相互独立、不共享 Python 环境、镜像和配置目录的模块：

- **Scene2Data**：把 3DGS 重建场景转换为导航采集数据，驱动 SUPER 规划器与 RoboKit 渲染器在容器中采集样本。
- **Video2Data**：视频主链流水线，覆盖接入、质检、分析范围、ViPE 轨迹估计与 sequence 导出，并保留终态独立验收。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| `pipelines/scene2data/` | 场景数据采集模块（独立 `.venv`、镜像与配置） |
| `pipelines/video2data/` | 视频主链（Python 包、页面与脚本） |
| `shared/` | 两个 pipeline 共用的纯 NumPy 数据合同、reader 与训练 loader |
| `docker/` | Scene2Data 采集、渲染与预处理镜像的 Dockerfile |

两个模块的运行入口分别位于各自 `scripts/` 目录，不共享 Python 环境；只通过 `shared/sequence_data/` 共享数据格式合同和只读 loader。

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

视频接入、质检、分析范围、ViPE 轨迹估计和 sequence 导出。当前只保留视频主链，不再包含生成视频、筛查实验或 ROS bag 分支。

### 整体流程

```mermaid
flowchart LR
    A[视频输入] --> B[register 登记]
    B --> C[quality 质检]
    C --> D[analysis 分析范围]
    D --> E[vipe 轨迹估计]
    E --> F[export sequence 导出]
    F --> G[verify 独立验收]
    G --> H[人工复核]
```

`export` 是终态操作，不是独立阶段；managed 主链只执行 4 个核心阶段。

### 阶段

| 阶段 | 做什么 | 主要输出 |
| --- | --- | --- |
| 接入登记 `register` | 校验文件哈希，保留来源信息 | Asset、来源记录 |
| 画质检查 `quality` | 解码、帧数/PTS、模糊、亮暗、冻结与闪烁 | 逐帧指标、异常区间 |
| 分析范围 `analysis` | 镜头变化 + 时间边界划分窗口 | 分析窗口、边界证据 |
| 轨迹估计 `vipe` | 固定使用 ViPE 估计相机轨迹、深度和内参 | 位姿、深度、内参产物 |
| 导出 `export` | 把通过验证的窗口写成 sequence 包 | `depth.npy`、`trajectory.npz`、`timestamps.npy`、`meta.json`、`record.json` |
| 独立验收 `verify` | 回读产物、模型证据和血缘 | 验收结果、失败原因 |

估计轨迹不等于真实飞控动作；没有独立参考时不宣称绝对精度。

### 目录

```text
pipelines/video2data/
  core/                  managed 主链、合同与运行基础设施
    runtime/             编排与运行主干（workflow/run_video_dataset/managed_dataset/prepare_video/manual/dataset_bundle/config/run_config/sections/setup_env）
    stages/              registry、四阶段实现以及 export/verify 模块
    review/              复核服务与磁盘清理
    shared/              共用机制与合同（base/io/storage/lineage/contracts/utils/schemas/runtime/sequence_data，含 run_state）
  configs/              运行配置模板（base.yaml / example.yaml）
  scripts/               宿主入口（setup.sh / run.sh / review.sh）
  docs/                  操作说明、方法与教程
  tests/                 按 core / shared / scripts / browser 分组的测试
```

### 入口

```bash
# 主链运行
PYTHONPATH=pipelines:. python -m video2data.core init --config <runtime-config.json>
PYTHONPATH=pipelines:. python -m video2data.core step --config <runtime-config.json> --run-id <UUID> --stage register

# 统一入口
PYTHONPATH=pipelines:. python -m video2data.core.runtime operators
PYTHONPATH=pipelines:. python -m video2data.core.runtime run --config <run.yaml> --workflow video_to_review
```

默认配置在 `pipelines/video2data/configs/base.yaml`，运行配置 schema 在 `pipelines/video2data/core/shared/schemas/run_config.schema.json`。

### 复核

当前 Run 不提供网页中间查看；单步状态和结果用 `python -m video2data.core init/stages/step/result` 命令行读取。正式 sequence 数据集包根只有一个自包含 `review.html`，用浏览器直接打开即可离线复核，不需要本地服务；页面内嵌执行血缘与 Marquez 风格关系图，同目录 `lineage.json` 保存机器可读副本；复核意见保存在浏览器本地并可导出/导入 JSON。

### 测试

```bash
PYTHONPATH=pipelines:. .venv/bin/python -m pytest pipelines/video2data/tests -q
```

完整说明见 [pipelines/video2data/README.md](pipelines/video2data/README.md) 和 [docs/pipeline.md](docs/pipeline.md)。

发布物是 review 结果，不自动等于训练准入；模型、GPU 或血缘服务不可用时明确报错或标记 blocked。旧九阶段执行/发布链与相关页面已退出支持；旧 schema 导出包不再兼容，需用当前代码重新导出。从旧配置迁移时请删除 `common.qwen`、`common.run.annotation_workers`、`phash_distance` 与 `tasks` 字段，否则配置校验会返回 `removed_config_field: <path>`。
