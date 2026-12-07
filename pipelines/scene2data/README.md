# scene2data — 场景数据采集模块

独立于视频清洗流程的场景数据采集模块。自带 `scripts/`、`runtime/`、`tools/`、`configs/`、`vendor/` 和测试，运行环境不与 `pipelines/video2data/` 共享。

## 来源

- 上游采集仓库提交：`9a322284ca6493ea11f56338ef75c303a0e61fc5`，另含 2026-12-07 时工作树的 6 个未提交改动（PLY 输入暂存与 `--cleanup`）。
- SUPER 与 RoboKit 都是 git submodule，分支均为 `foundry`（`https://github.com/ZhaoQiiiii/SUPER`、`https://github.com/ZhaoQiiiii/RoboKit`）。版本记录见 [`vendor/VENDORED.md`](vendor/VENDORED.md)。

## 公开入口

公开入口都在仓库根目录的 `pipelines/scene2data/scripts/`：

- [`run_collect.sh`](../../pipelines/scene2data/scripts/run_collect.sh)：采集（单场景 / 整个数据集）
- [`run_build.sh`](../../pipelines/scene2data/scripts/run_build.sh)：在采集容器内编译 SUPER 工作区（首次采集前必须执行一次）
- [`run_setup.sh`](../../pipelines/scene2data/scripts/run_setup.sh)：构建镜像并准备宿主机 `.venv`

```bash
bash pipelines/scene2data/scripts/run_collect.sh --help
bash pipelines/scene2data/scripts/run_collect.sh --scene 0001_839920
bash pipelines/scene2data/scripts/run_setup.sh all
bash pipelines/scene2data/scripts/run_build.sh
bash pipelines/scene2data/scripts/run_build.sh --rebuild
```

`run_collect.sh` 只保留两种模式：`scene`（默认，单场景）和 `dataset`（遍历整个数据集）。批量采集与数据管理使用独立入口 `runtime/utils/batch.sh`、`runtime/utils/manager.sh`；编译与镜像构建使用 `run_build.sh` 和 `run_setup.sh`。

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
| `scripts/` | 宿主入口（`run_collect.sh` / `run_build.sh` / `run_setup.sh`） |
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

## 渲染器服务模式

默认使用常驻 service：一个 `zero-foundry-robokit-service` 容器为单个或多个采集容器提供 gsplat/lidar 渲染。采集容器通过 HTTP/JSON 会话 API 创建 session，并在自己容器内运行本地 ROS bridge：

```bash
bash pipelines/scene2data/scripts/run_collect.sh \
  --scene 0001_839920 --yes --no-attach
```

服务容器加入私有网络 `zero-foundry-render`，默认最多 2 个并发 session，可通过 `ZW_RENDERER_SERVICE_MAX_SESSIONS` 调整。

`--rviz` 会在宿主机启动一个 host-network RViz sidecar（`zero-foundry-rviz-<采集容器名>`），通过采集容器在 render network 上的 ROS master 连接；采集容器保持无头，不挂载 X11。RViz sidecar 启动失败只警告，不中断采集。batch 暂不支持 `--rviz`。

常用环境变量：

| 变量 | 默认 |
| --- | --- |
| `ZW_RENDERER_NETWORK` | `zero-foundry-render` |
| `ZW_RENDERER_SERVICE_CONTAINER` | `zero-foundry-robokit-service` |
| `ZW_RENDERER_SERVICE_PORT` | `8080` |
| `ZW_RENDERER_SERVICE_MAX_SESSIONS` | `2` |
| `ZW_RENDERER_SERVICE_URL` | `http://zero-foundry-robokit-service:8080` |

详细 API、client 命令、容量/TTL 和验收步骤见 [`runtime/renderer_service/README.md`](runtime/renderer_service/README.md)。

## 环境与测试

宿主机依赖放在模块自己的 `.venv`，不要使用仓库根 `.venv`：

```bash
bash pipelines/scene2data/scripts/run_setup.sh
pipelines/scene2data/.venv/bin/python -m unittest discover -s pipelines/scene2data/tests -v
```

根目录的 pytest 通过 `pipelines/pyproject.toml` 的 `norecursedirs` 跳过本模块；采集测试必须用上面的独立命令运行。

## WAM 训练包导出

采集成功归档后，`collect_scene.sh` 会自动调用独立入口生成 Phase 1/Phase 2 训练包：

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
  output_dir: ""          # 空 = <data_output_dir>/wam
```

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
