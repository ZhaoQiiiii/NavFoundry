# scene2data — 场景数据采集模块

独立于视频清洗流程的场景数据采集模块。自带 `scripts/`、`runtime/`、`tools/`、`configs/`、`vendor/` 和测试，运行环境不与 `pipelines/video2data/` 共享。

## 来源

- 上游采集仓库提交：`9a322284ca6493ea11f56338ef75c303a0e61fc5`，另含 2026-12-07 时工作树的 6 个未提交改动（PLY 输入暂存与 `--cleanup`）。
- SUPER 与 RoboKit 都是 git submodule，分支均为 `foundry`（`https://github.com/ZhaoQiiiii/SUPER`、`https://github.com/ZhaoQiiiii/RoboKit`）。版本记录见 [`vendor/VENDORED.md`](vendor/VENDORED.md)。

## 公开入口

公开入口都在仓库根目录的 `pipelines/scene2data/scripts/`：

- [`collect.sh`](../../pipelines/scene2data/scripts/collect.sh)：按 YAML `collection.mode` 采集单场景或整个数据集
- [`build.sh`](../../pipelines/scene2data/scripts/build.sh)：在采集容器内编译 SUPER 工作区（首次采集前必须执行一次）
- [`setup.sh`](../../pipelines/scene2data/scripts/setup.sh)：构建镜像并准备宿主机 `.venv`

```bash
bash pipelines/scene2data/scripts/collect.sh --help
bash pipelines/scene2data/scripts/collect.sh --config pipelines/scene2data/configs/zerowam.yaml
bash pipelines/scene2data/scripts/setup.sh all
bash pipelines/scene2data/scripts/build.sh
bash pipelines/scene2data/scripts/build.sh --rebuild
```

单场景和数据集采集共用一个入口，模式由 YAML 的 `collection.mode` 决定；批量采集与数据管理使用独立入口 `runtime/utils/batch.sh`、`runtime/utils/manager.sh`；编译与镜像构建使用 `build.sh` 和 `setup.sh`。

## 采集模式

由 `configs/base.yaml` 的 `collection` 段决定：

| 字段 | 说明 |
|---|---|
| `mode` | `scene` 或 `dataset` |
| `scene_path` | scene 模式的场景目录；可写绝对路径，也可写数据集下的目录名 |
| `dataset_path` | 数据集目录绝对路径；据此解析 `DATASETS_DIR` / `DATASET_NAME` |
| `batch` | dataset 模式预留开关；当前只做校验和导出，不接线 |
| `rviz` / `assume_yes` / `attach` | scene 模式运行行为 |
| `max_scenes` / `start_at` / `stop_on_error` / `dry_run` | dataset 模式运行行为 |
| `clean_tmp` | 每个场景采集成功后删除该场景预处理 `output/` |
| `depth_width` / `depth_height` | `depth.npy` 输出分辨率；默认 `640×480`，FlowPilot 配置设为 `160×96` |
| `gsplat_params` | 渲染相机参数文件；默认 `gsplat_params.yaml`，FlowPilot 使用 `gsplat_params_flowpilot.yaml` |

`collect.sh` 只接受 `--config`；其余参数全部来自 YAML。读取 YAML 后分发到 `runtime/utils/scene_entry.sh` 或 `runtime/utils/dataset_entry.sh`。

dataset 模式只枚举包含 `.ply` 输入的场景，不再要求预先存在 `output/3dgs.ply`；每个场景在创建采集容器前由 `scene_entry.sh` 逐场景预处理，采集成功后按 `clean_tmp` 决定是否删除该场景的 `output/`。

### 变量分层

- `read_config.py` 把 YAML 值导出为 `CFG_*`，例如 `CFG_RECORD_COLOR`；
- `config.sh` 将 `CFG_*` 展开为无前缀的生效变量，例如 `RECORD_COLOR`；
- 只有 `VISUALIZATION_MODE`、`LIDAR_RENDER_ENABLED`、`TARGET_SCENE_NAME`、`RECORD_COLOR`、`RECORD_DEPTH`、`CAPTURE_FPS`、`MAX_SCENES_NUM`、`TARGET_TYPE`、`TARGETS_NUM`、`TASK_GROUPS_NUM`、`GSPLAT_PARAMS` 允许调用方用同名环境变量覆盖；其余变量始终以 YAML 为准；
- `CFG_*` 是内部配置层，脚本和用户应使用无前缀的生效变量。

## 运行标识

- 采集镜像：`zero-foundry:scene2data`
- 渲染镜像：`robokit:latest`
- 预处理镜像：`splat-transform:latest`
- 容器内仓库挂载：`/workspace/ZeroFoundry`
- 容器内 Python venv：`/opt/zero-foundry`
- 容器名与 tmux 会话名：`zero-foundry`
- JSON schema 前缀：`zero-foundry/`

## 目录

| 路径 | 用途 |
| --- | --- |
| `configs/` | 采集 YAML 配置（`base.yaml` 与覆盖示例） |
| `scripts/` | 宿主入口（`collect.sh` / `build.sh` / `setup.sh`） |
| `runtime/` | 采集运行时（`collect_*`）、工具脚本（`utils/`）与渲染服务（`renderer_service/`） |
| `tools/` | 批量调度、导航评估与点云加工工具 |
| `tests/` | `unittest` 测试 |
| `vendor/SUPER/` | SUPER 规划器源码（git submodule，分支 `foundry`） |
| `vendor/RoboKit/` | RoboKit 工具源码（git submodule，分支 `foundry`） |
| `data/` | 采集输出（git 忽略） |
| `temp/` | 临时文件（git 忽略） |

运行日志写到模块内的 `pipelines/scene2data/logs/<时间戳>/`（已 git 忽略）。

## 采集数据布局

离散任务（`target_type: point`）按 `Group → Target` 归档，不再有 `point/`、`execution/`、`staging/`、`ready/` 层：

```text
data/InteriorGS/0001_839920/
├── states.json      # 场景采集状态与不可达目标区域
├── records.json     # 场景级派生汇总（可重建）
└── 1/1              # group/target
    ├── depth.npy
    ├── trajectory.npz
    ├── timestamps.npy
    ├── goal.json
    ├── meta.json
    ├── record.json
    └── rgb.npy      # 可选；record_color=true 时存在
```

每组默认 5 个目标，即 5 个样本；单场景默认 10 组，即 50 个样本。连续任务每组只产生 1 个样本，`goal.json` 是整条轨迹的最终目标。

目标生成器按场景占据率动态计算相邻目标间距，但上限硬限制为 `4.5m`（`planning_horizon=5.0m` 的 90%），避免目标超出规划视野造成初始路径截断。相邻目标之间还要求直线净空；跨墙、需要绕行的目标会被拒绝，避免生成墙另一侧的目标。

`<scene>/states.json` 记录该场景的采集状态（`finished` / `partial` / `failed` / `interrupted`）、退出码和不可达目标区域，按 `target_type` 分开存储；下一次采集据此跳过已完成/失败场景，并排除历史不可达区域。`scene` 模式在创建容器前读取该状态；`finished`/`failed` 场景直接以退出码 `10` 跳过，不会启动容器或 RViz。`records.json` 是可重建的派生汇总（场景结束时自动刷新，也可用 `manager.sh record` 重建），只用于统一查看，不作为发布依据。数据直接位于 `<output>/<dataset>/<scene>/<group>/<target>`，没有 `progress/`、`target_failures/`、`ready/`、`staging/` 层。

`partial` 场景重跑会自动续采：按组内已发布样本数计算剩余目标，起点取最后一个样本的末状态（必要时吸附到最近安全点），目标编号从已有最大编号 +1 继续，并排除已发布目标附近区域。

深度是必需数据，`record_color` 控制是否另写 `rgb.npy`。`depth.npy` 默认 `640×480`；FlowPilot 配置通过 `collection.gsplat_params: gsplat_params_flowpilot.yaml` 使用 `160×96`、90° 水平 FOV 的相机，并通过 `collection.depth_width/depth_height` 保持输出尺寸一致。DataSaver 会在尺寸不一致时同步缩放 `meta.json` 的 `K/P`。`depth.npy`、`trajectory.npz` 各字段与 `timestamps.npy` 行数必须一致；时间戳取深度帧 header，轨迹状态与深度时间允许最多 `0.02 s` 同步误差。`trajectory.npz` 的 `a/j` 由 `v` 沿深度时间轴做有限差分补齐，是派生估计值；`goal.json` 只记录最终到达的目标，不保存目标调整历史。

渲染器 `publish_rate`、odom/state、DataSaver 统一为 30 Hz；一个目标点在内存累积（payload 上限 4 GiB），结束后一次性原子写盘。`record.json` 在所有数据文件之后由 `run_data_saver.sh` 原子写入，`status=ok` 是样本已发布的唯一标记；`DataSaver` 只有在目标到达、尾帧收尾完成且 finalize 成功时才以 0 退出。崩溃残留目录不会被 retention、batch、records.json 汇总或导航读取。

窗口切分、`state_goal`、动作拟合等预处理由 ZeroWAM 负责，本模块不再导出 WAM/Phase 2 训练包。

## 失败恢复与部分样本

单个目标失败不再回滚整组数据：

- 离散任务每轮先执行 `run_rotate.sh` 原地旋转；旋转成功后才启动 Goal Sender 和 Data Saver，旋转失败单独记为 `rotation_failed`，不会写入 `failed_targets`；
- Goal Sender 使用两级无进展看门狗：目标发送后 `3s` 内到当前目标的净距离减少不足 `0.25m` 判定 `goal_no_motion`；已有进展后连续 `10s` 没有距离改善且速度接近静止判定 `goal_stalled`；两者均以退出码 `42` 结束当前目标；
- `group.sh` 立即停止当前轮次，只删除未完成样本（没有 `record.json(status=ok)` 的目录），保留之前成功样本，并以退出码 `7` 结束当前组；
- `scene.sh` 将部分组归档为 `partial`，继续处理后续组；场景有部分数据时退出码为 `1`，全部组失败且无数据时为 `2`；
- Data Saver 非零退出会写失败标记，组循环立即失败，不再空等 60 秒超时。

目标失败区域会写入场景的 `<scene>/states.json`（`failed_targets`）；下一次目标生成会跳过半径内的候选点，默认半径 `2m`。batch 重试复用冻结计划时不会重新生成目标，排除只在新的规划阶段生效。可用环境变量调整：`GOAL_NO_MOTION_TIMEOUT`（默认 `3.0s`）、`GOAL_STALL_TIMEOUT`（默认 `10.0s`）、`GOAL_MOVEMENT_EPS`（默认 `0.25m`）、`GOAL_PROGRESS_EPS`、`GOAL_STALL_SPEED`、`TARGET_EXCLUDE_RADIUS`。3s 分支按到当前目标的净接近距离判定，绕行或多航点导致长时间不接近但仍在运动的情况可能被提前判定；真实运行需记录误放弃率。

`partial` 场景重跑时会自动续采未完成组：只补采缺失目标，保留已有样本，目标编号接续；续采失败时状态保持 `partial`，可再次重试。续采完成前会校验整个场景的所有组，不会只补完一个组就标记 `finished`。同一次 dataset 运行内，`dataset.sh` 还会按 `SCENE_RETRY_BUDGET`（默认 `1`，`0` 关闭）自动重试 partial 或 failed 场景：partial 场景重新计算 `resume-info` 后续采；failed（退出码 `2`、0 样本）场景先清理空组目录，再重新生成目标采集，并保留 `failed_targets` 作为排除区域。预算耗尽后保持原状态并继续下一个场景。该重试是 scene 级重启，不是组内热重采样。batch 模式下 `partial` 组不会进入 `manifest.commit_group`，但数据保留在 attempt 目录，供诊断或后续重试。

未启用开阔区域硬过滤：诊断中成功目标 5 的 clearance 为 `0.525m`，低于失败目标 9 的 `0.594m`，固定阈值会误杀已知成功目标。

本方案的验收：全量 unittest `633` 项通过；自动重试只用 stub 验证，不启动 Docker/ROS。真实验收需至少在一个包含 partial 场景的采集运行中记录：首次失败到重试开始的延迟、每个成功样本的总耗时、`goal_no_motion` 与 `goal_stalled` 的比例，以及重试后成功的目标（误放弃）。

## 渲染器服务模式

默认使用常驻 service：一个 `zero-foundry-robokit-service` 容器为单个或多个采集容器提供 gsplat/lidar 渲染。采集容器通过 HTTP/JSON 会话 API 创建 session，并在自己容器内运行本地 ROS bridge：

```bash
bash pipelines/scene2data/scripts/collect.sh
```

服务容器加入私有网络 `zero-foundry-render`，默认最多 2 个并发 session，可通过 `RENDERER_SERVICE_MAX_SESSIONS` 调整。

`collection.rviz: true` 会在宿主机启动一个 host-network RViz sidecar（`zero-foundry-rviz-<采集容器名>`），通过采集容器在 render network 上的 ROS master 连接；采集容器保持无头，不挂载 X11。RViz sidecar 启动失败只警告，不中断采集。batch 暂不支持 RViz。

常用环境变量：

| 变量 | 默认 |
| --- | --- |
| `RENDERER_NETWORK` | `zero-foundry-render` |
| `RENDERER_SERVICE_CONTAINER` | `zero-foundry-robokit-service` |
| `RENDERER_SERVICE_PORT` | `8080` |
| `RENDERER_SERVICE_MAX_SESSIONS` | `2` |
| `RENDERER_SERVICE_URL` | `http://zero-foundry-robokit-service:8080` |

详细 API、client 命令、容量/TTL 和验收步骤见 [`runtime/renderer_service/README.md`](runtime/renderer_service/README.md)。

## 环境与测试

宿主机依赖放在模块自己的 `.venv`，不要使用仓库根 `.venv`：

```bash
bash pipelines/scene2data/scripts/setup.sh
pipelines/scene2data/.venv/bin/python -m unittest discover -s pipelines/scene2data/tests -v
```

根目录的 pytest 通过 `pipelines/pyproject.toml` 的 `norecursedirs` 跳过本模块；采集测试必须用上面的独立命令运行。

## 与视频模块的边界

- 采集模块不 import `pipelines/video2data/`，视频模块也不 import 本模块。
- 两者不共享 `configs/`、Python 环境、镜像或数据目录。
- 视频清洗仍使用 `pipelines/video2data/`、`pipelines/video2data/scripts/pipeline/`、根 `configs/` 和根 `.venv`。
