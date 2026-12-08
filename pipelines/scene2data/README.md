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
| `rviz` / `assume_yes` / `attach` / `cleanup_output` | scene 模式运行行为 |
| `max_scenes` / `start_at` / `clean_before` / `stop_on_error` / `dry_run` | dataset 模式运行行为 |

`collect.sh` 只接受 `--config`；其余参数全部来自 YAML。读取 YAML 后分发到 `runtime/utils/scene_entry.sh` 或 `runtime/utils/dataset_entry.sh`。

### 变量分层

- `read_config.py` 把 YAML 值导出为 `CFG_*`，例如 `CFG_RECORD_COLOR`；
- `config.sh` 将 `CFG_*` 展开为无前缀的生效变量，例如 `RECORD_COLOR`；
- 只有 `VISUALIZATION_MODE`、`LIDAR_RENDER_ENABLED`、`TARGET_SCENE_NAME`、`RECORD_COLOR`、`RECORD_DEPTH`、`CAPTURE_FPS`、`MAX_SCENES_NUM`、`TARGET_TYPE`、`TARGETS_NUM`、`TASK_GROUPS_NUM` 允许调用方用同名环境变量覆盖；其余变量始终以 YAML 为准；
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

离散任务（`target_type: point`）按 `Group → Target` 归档，不再有 `point/` 和 `execution/` 层：

```text
data/staging/InteriorGS/0001_839920/1/1
├── depth.npy
├── state.npy
├── quat.npy
├── timestamps.npy
├── meta.json
├── expert.npz
├── events.jsonl
├── README.txt
└── saver_result.json
```

每组默认 5 个目标，即 5 个样本；单场景默认 10 组，即 50 个样本。连续任务每组只产生 1 个样本。

`collection.record_color` / `collection.record_depth` 控制是否保存彩色图和深度图，至少开启一种；`base.yaml` 默认只采集深度。`record_color=true` 时另写 `rgb.npy`。渲染器 `publish_rate`、odom/state、DataSaver 统一为 30 Hz；一个目标点在内存累积（payload 上限 4 GiB），结束后用 `open_memmap` 一次性写盘。`saver_result.json(status=ok)` 最后原子写入，是样本已发布的唯一标记；崩溃残留数组不会被 batch、索引、导航或 WAM 导出消费。

WAM 开启时另写 `recording.json` / `frames.jsonl`；帧行用 `depth.npy` / `rgb.npy` + `depth_index` / `rgb_index` 引用数组，不再写逐帧图片。goal 始终写入 `events.jsonl`，索引和 WAM 都从事件读取目标位姿。

## 失败恢复与部分样本

单个目标失败不再回滚整组数据：

- Goal Sender 连续 `10s` 没有距离改善且速度接近静止时判定目标不可达，退出码 `42`；
- `group.sh` 立即停止当前轮次，只删除未完成样本（没有 `saver_result.json(status=ok)` 的目录），保留之前成功样本，并以退出码 `7` 结束当前组；
- `scene.sh` 将部分组归档为 `partial`，继续处理后续组；场景有部分数据时退出码为 `1`，全部组失败且无数据时为 `2`；
- Data Saver 非零退出会写失败标记，组循环立即失败，不再空等 60 秒超时。

目标失败区域会追加到 `data/target_failures/<dataset>_<scene>.jsonl`；下一次目标生成会跳过半径内的候选点，默认半径 `2m`。batch 重试复用冻结计划时不会重新生成目标，排除只在新的规划阶段生效。可用环境变量调整：`GOAL_STALL_TIMEOUT`、`GOAL_PROGRESS_EPS`、`GOAL_STALL_SPEED`、`TARGET_EXCLUDE_RADIUS`。

batch 模式下 `partial` 组不会进入 `manifest.commit_group`，但数据保留在 attempt 目录，供诊断或后续重试。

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

## WAM 训练包导出

采集成功归档后，`runtime/scene.sh` 会自动调用独立入口生成 Phase 1/Phase 2 训练包：

```bash
bash pipelines/scene2data/runtime/utils/build_wam_dataset.sh \
  --config pipelines/scene2data/configs/base.yaml \
  --source pipelines/scene2data/data/staging/<dataset>/<scene> \
  --output pipelines/scene2data/data/wam
```

输出是 `<output>/<export_id>/dataset.json` 加 `clips/<clip_id>/{depth.npy,samples.npz,phase2_samples.npz?}`；同一份 `depth.npy` 被 `samples.npz` 和可选的 `phase2_samples.npz` 共用。`samples.npz` 只保存 `frame_indices`，不复制深度。原始采集目录不移动、不删除；导出失败可用同一命令重试，已发布的同身份结果会被复用。

配置在 YAML 的 `wam_export` 段：

```yaml
wam_export:
  enabled: true
  phases: [1, 2]
  v_cmd_mps: 3.0          # null 时只允许 Phase 1
  camera_pitch_deg: 0.0   # 与 meta.json.camera.pitch_deg 一致
  clean_raw_after_export: false  # 导出成功后删除原始采集目录
  output_dir: ""          # 空 = <data_output_dir>/wam
```

`clean_raw_after_export=true` 时，场景导出成功且退出码为 0 后删除该场景的原始采集目录；导出失败、Phase 2 请求未满足或 WAM 关闭时不会删除。删除后无法重新导出、补做 Phase 2 或重新生成索引，开启前请确认 WAM 包已可用。该选项只作用于单场景/数据集采集流程，batch 调度器不走这条清理路径。

Phase 2 独立门禁：`meta.json.fps >= 29.7`、实际 `camera.pitch_deg` 与 `camera_pitch_deg` 一致、`meta.json.v_cmd_mps` 与 `v_cmd_mps` 一致、`expert.npz` 覆盖 `[anchor, anchor+1.6 s]`。任一失败只跳过 Phase 2，Phase 1 继续导出。当前采集链路为 30 Hz、pitch 0°、`v_cmd=3.0 m/s`；FlowPilot 默认的 -15°、6.0 m/s 是对照值，训练/推理必须使用数据实际配置。

退出码约定：

- `0`：采集/导出完成，请求的阶段均可用；
- `20`：训练包已发布，但请求了 Phase 2 而没有有效动作（或缺少 `v_cmd_mps`）；
- `21`：没有可发布的训练包（例如没有已关闭的 recording）；
- 采集本身失败时保持采集原退出码，不被导出状态覆盖。

`phase2_samples.npz` 只在 `K>0` 时存在；Phase 2 还要求渲染 pose 与图像的时间/身份关联已核实（`render_pose_verified=true`）。Phase 2 动作来自 `expert.npz` 记录的 SUPER plan：按 anchor 绝对时间重新求值 `[anchor, anchor+1.6 s]`，转到当前 body frame 后用当前 `p0/v0/a0` 约束拟合 7 阶 Bernstein，取 `b3..b7` 作为 `action_free`；`prev_ctrl` 只使用上一 anchor 当时可见的 plan。

batch 模式不在 attempt 内自动导出；`scheduler.py` 只在 `manifest.commit_group` 接受并冻结逻辑组后，对 `artifacts/<scene_key>/<group_id>/<attempt_id>` 调用同一 `build_dataset`。

## 与视频模块的边界

- 采集模块不 import `pipelines/video2data/`，视频模块也不 import 本模块。
- 两者不共享 `configs/`、Python 环境、镜像或数据目录。
- 视频清洗仍使用 `pipelines/video2data/`、`pipelines/video2data/scripts/pipeline/`、根 `configs/` 和根 `.venv`。
