# scene2data — 场景数据采集模块

独立于视频清洗流程的场景数据采集模块。自带 `scripts/`、`runtime/`、`tools/`、`configs/`、`vendor/` 和测试，运行环境不与 `pipelines/video2data/` 共享。

## 来源

- 上游采集仓库提交：`9a322284ca6493ea11f56338ef75c303a0e61fc5`，另含 2026-12-07 时工作树的 6 个未提交改动（PLY 输入暂存与 `--cleanup`）。
- SUPER 与 RoboKit 都是 git submodule，分支均为 `foundry`（`https://github.com/ZhaoQiiiii/SUPER`、`https://github.com/ZhaoQiiiii/RoboKit`）。版本记录见 [`vendor/VENDORED.md`](vendor/VENDORED.md)。

## 公开入口

公开入口都在仓库根目录的 `pipelines/scene2data/scripts/`：

- [`collect.sh`](../../pipelines/scene2data/scripts/collect.sh)：按 YAML `collection.mode` 采集单场景或整个数据集；加 `--batch` 启动多容器批量采集
- [`build.sh`](../../pipelines/scene2data/scripts/build.sh)：在采集容器内编译 SUPER 工作区（首次采集前必须执行一次）
- [`setup.sh`](../../pipelines/scene2data/scripts/setup.sh)：构建镜像并准备宿主机 `.venv`
- [`view.sh`](../../pipelines/scene2data/scripts/view.sh)：本地或远端查看数据集预览 `index.html`

```bash
bash pipelines/scene2data/scripts/collect.sh --help
bash pipelines/scene2data/scripts/collect.sh --config pipelines/scene2data/configs/zerowam.yaml
bash pipelines/scene2data/scripts/collect.sh --batch --config pipelines/scene2data/configs/zerowam.yaml
bash pipelines/scene2data/scripts/setup.sh all
bash pipelines/scene2data/scripts/build.sh
bash pipelines/scene2data/scripts/build.sh --rebuild
```

单场景和数据集采集共用一个入口，模式由 YAML 的 `collection.mode` 决定；`--batch` 分发到 `runtime/utils/batch.sh` 启动多容器批量采集，批次参数来自 YAML 的 `batch` 段；数据管理使用独立入口 `runtime/utils/manager.sh`；编译与镜像构建使用 `build.sh` 和 `setup.sh`。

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
| `clean_tmp` | 每个场景采集成功后删除该场景预处理 `output/`；解压后的场景根 `3dgs.ply` 保留 |
| `depth_width` / `depth_height` | `depth.npy` 输出分辨率；默认 `640×480`，FlowPilot 配置设为 `160×96` |
| `gsplat_params` | 渲染相机参数文件；默认 `gsplat_params.yaml`，FlowPilot 使用 `gsplat_params_flowpilot.yaml` |

`collect.sh` 只接受 `--config` 和 `--batch`；其余参数全部来自 YAML。读取 YAML 后按模式分发到 `runtime/utils/scene_entry.sh`、`runtime/utils/dataset_entry.sh` 或 `runtime/utils/batch.sh`（`--batch`）。

批量采集参数位于 YAML 顶层 `batch` 段：

| 字段 | 说明 |
|---|---|
| `batch_id` | 批次 ID；空 = `batch_<YYYYMMDD_HHMM>`；同名批次用于恢复 |
| `concurrency` | 并发采集容器数：`auto` 或正整数 |
| `gpu` | 固定 GPU UUID 或 `all`；空 = 按场景轮转可用 GPU |
| `timeout` | 单次场景容器超时（秒） |
| `close_partial` | 批次未完成时显式部分关闭，未完成场景标记 `cancelled` |

`max_scenes` 沿用 `collection.max_scenes`，`groups`/`targets` 沿用 `task.*`。

批量采集为每个场景启动一个一次性 base 容器，容器名为 `zf-<batch_id>-dataset_<dataset>-scene_<scene>`；场景采集成功或失败后容器都会销毁，不做 attempt 重试。场景失败或部分失败后直接进入终态，重采需要使用新的批次 ID。

dataset 模式只枚举包含 `.ply` 输入的场景，不再要求预先存在 `output/3dgs.ply`；每个场景在创建采集容器前由 `scene_entry.sh` 逐场景预处理，采集成功后按 `clean_tmp` 决定是否删除该场景的 `output/`。解压后的 `3dgs.ply` 作为权威文件保留在场景根目录；`output/3dgs.ply` 只是采集期间的兼容软链，会随 `output/` 一起删除。

`collection.start_at` 支持三种取值：空字符串从排序后的第一个场景开始；具体场景名从该场景（含）开始；`auto` 从第一个从未尝试过（没有状态记录）的场景开始。`auto` 不关心场景命名格式，适用于任意名称的数据集。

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
| `scripts/` | 宿主入口（`collect.sh` / `build.sh` / `setup.sh` / `view.sh`） |
| `runtime/` | 采集运行时（`collect_*`）、工具脚本（`utils/`）与渲染服务（`renderer_service/`） |
| `tools/` | 批量调度、导航评估与点云加工工具 |
| `tests/` | `unittest` 测试 |
| `vendor/SUPER/` | SUPER 规划器源码（git submodule，分支 `foundry`） |
| `vendor/RoboKit/` | RoboKit 工具源码（git submodule，分支 `foundry`） |
| `data/` | 采集输出（git 忽略） |
| `temp/` | 临时文件（git 忽略） |

运行日志写到模块内的 `pipelines/scene2data/logs/<时间戳>/`（已 git 忽略）。

## 采集数据布局

离散任务（`target_type: point`）把每个目标归档为场景下的一段并列序列；正式布局是 flat，采集批次内部仍保留 `group/target`：

```text
data/InteriorGS/0001_839920/
├── states.json            # 场景采集状态与不可达目标区域
├── records.json           # 场景级派生汇总（可重建，scene-records-v2）
├── g001_t001/  # 组1目标1，一个 sequence
│   ├── depth.npy
│   ├── trajectory.npz
│   ├── timestamps.npy
│   ├── meta.json
│   ├── record.json
│   └── rgb.npy            # 可选；record_color=true 时存在
├── g001_t002/
└── g010_t005/  # 10组×5目标 = 50个并列目录
```

名称最少三位补零、不设上限（`g000_t001`、`g1000_t1001`）；组号支持非负整数。每个 sample 的 `record.json` 增加可选 `sequence_id`，与目录名一致；旧 grouped 布局 `<scene>/<group>/<target>/` 仍可读取和续采，`records.json` 会同时汇总两种布局，`layout` 不再参与身份。临时 `collect_data/<数字>/` 和 batch 场景工作目录内部的 `groups/artifacts/manifests` 不属于正式布局，继续使用 grouped。

每组默认 5 个目标，即 5 个样本；单场景默认 10 组，即 50 个样本。

目标生成器按场景占据率动态计算相邻目标间距，但上限硬限制为 `4.5m`（`planning_horizon=5.0m` 的 90%），避免目标超出规划视野造成初始路径截断。相邻目标之间还要求直线净空；跨墙、需要绕行的目标会被拒绝，避免生成墙另一侧的目标。

`<scene>/states.json` 记录该场景的采集状态（`finished` / `partial` / `failed` / `interrupted`）、退出码和不可达目标区域，按 `target_type` 分开存储；下一次采集据此跳过已完成/失败场景，并排除历史不可达区域。`scene` 模式在创建容器前读取该状态；`finished`/`failed` 场景直接以退出码 `10` 跳过，不会启动容器或 RViz。`records.json` 是可重建的派生汇总（场景结束时自动刷新，也可用 `manager.sh record` 重建），只用于统一查看，不作为发布依据。正式数据直接位于 `<output>/<dataset>/<scene>/g<组>_t<目标>`，没有 `progress/`、`target_failures/`、`ready/`、`staging/` 层。

`partial` 场景重跑会自动续采：按 `list_scene_samples` 的 record 分组统计组内已发布样本数，剩余目标按成功数计算；起点取最后一个已发布样本的末状态（必要时吸附到最近安全点），目标编号接续记录的 `target_index`，未发布/损坏目录只占号、不提供续采姿态，并排除已发布目标附近区域。布局冲突（同一身份多个已发布副本、record 与路径矛盾）会让 CLI 非零退出，不会伪装成 0 个样本重新采集。

### 旧 grouped 布局迁移

`tools/data_manager/migrate_scene_layout.py` 默认 dry-run，只打印计划；确认后显式 `--apply` 复制到新的输出根，源目录不删除、不改写：

```bash
# 先看计划
python3 pipelines/scene2data/tools/data_manager/migrate_scene_layout.py \
  --scene-dir /data/output/InteriorGS/0001_839920

# 复制到新根；配额用于核对完成声明
python3 pipelines/scene2data/tools/data_manager/migrate_scene_layout.py \
  --scene-dir /data/output/InteriorGS/0001_839920 \
  --output-root /data/flat-output --apply \
  --expected-groups 10 --targets-per-group 5
```

每个目标复制到目标父目录的 staging，逐文件核对 SHA-256、补齐 record 身份、重建 `records.json` 后整体 rename；既有目标拒绝覆盖。源 `states.json` 的 `finished` 与有效样本配额矛盾时，目标写成 `partial`。预览 `index.html` 在场景发布后单独原子重建，失败只报告重建命令，不回滚已验证样本。读取兼容不等于已自动迁移。

深度是必需数据，`record_color` 控制是否另写 `rgb.npy`。`depth.npy` 默认 `640×480`，以 `float32` 米 + `NaN` 无效值写出；FlowPilot 配置通过 `collection.gsplat_params: gsplat_params_flowpilot.yaml` 使用 `160×96`、90° 水平 FOV 的相机，并通过 `collection.depth_width/depth_height` 保持输出尺寸一致。DataSaver 会在尺寸不一致时同步缩放 `meta.json` 的 `K/P`。`depth.npy`、`trajectory.npz` 各字段与 `timestamps.npy` 行数必须一致；finalize 会把序列重采样到固定 30Hz 网格：`timestamps` 为 `t_first + k / 30`，深度取最近真实帧（不插值像素），`p/v` 线性插值、`q` 用 SLERP，`a/j` 在均匀网格上由 `v` 做有限差分。轨迹写出前归一化到 sequence 局部世界系，原始场景变换保存在 `meta.world_from_sequence`。独立 goal 文件不再生成。

渲染器 `publish_rate`、odom/state、DataSaver 统一为 30 Hz；一个目标点在内存累积（payload 上限 4 GiB），结束后一次性原子写盘。`record.json` 在所有数据文件之后由 `run_data_saver.sh` 原子写入，`status=ok` 是样本已发布的唯一标记；`DataSaver` 只有在目标到达、尾帧收尾完成且 finalize 成功时才以 0 退出。崩溃残留目录不会被 retention、batch、records.json 汇总或导航读取。

已有样本可以在采集结束后用离线工具转换（默认 dry-run，只报告行数变化；`--apply` 才写盘）：

```bash
python3 tools/data_collection/resample_samples.py --apply /path/to/sample_dir
```

只处理 `record.json.status == "ok"` 的样本；写入期间先把 `record.json` 改名为 `record.json.converting`，全部文件与 `meta.json` 校验通过后才写回，失败时样本保持未发布。

窗口切分、`state_goal`、动作拟合等预处理由下游训练流程负责，本模块不再导出 WAM/Phase 2 训练包。

## 数据预览 HTML

`tools/data_manager/preview_builder.py` 生成一个数据集级单文件查看器：

```bash
# 按实际 data_output_dir 替换
DATA_OUTPUT_ROOT=/inno/datasets/collected
python pipelines/scene2data/tools/data_manager/preview_builder.py \
  --dataset-dir "$DATA_OUTPUT_ROOT/InteriorGS" \
  --source-dir /inno/datasets/InteriorGS \
  --output "$DATA_OUTPUT_ROOT/InteriorGS/index.html"
```

运行时只有一个 `index.html`；深度、轨迹、JSON 和可选的 `3dgs.ply` 都按相对路径懒加载，不嵌入 HTML。`rgb.npy` 是可选的：存在时播放彩色序列，不存在时彩色面板保持黑色并显示 `未采集彩色图`。`3dgs.ply` 也是可选的 3D 点云层，缺失或加载失败不影响深度和轨迹。

界面顶部是统计条，主体保留三栏：左侧是带筛选的场景导航，中间依次是场景/样本信息、3D 场景与轨迹、共享播放条，右侧是彩色图与深度图序列。统计条显示场景数、已发布样本数、待关注场景数和快照生成时间，全部从 manifest 计算。

- 场景筛选为“全部/完成/待关注/空场景”，样本筛选为“全部/已发布/未发布”，都与文本搜索组合；当前查看项被筛掉时只提示“当前查看项不在筛选结果中”，不清空当前内容。待关注仅指 `partial`、`failed`、`interrupted`；`empty` 单独归类；未知状态显示原值。已发布严格使用 `sample.published`，样本 `ok` 不等于已发布。
- 彩色图与深度共用一套播放/暂停、上一帧/下一帧、时间轴和帧号/时间；选择样本后仍自动以 30 Hz 播放。未选择样本、加载中、正常未采集和加载失败分开展示。
- 未采集 RGB 时不会请求 `rgb.npy`；声明存在但 404、格式错误或与深度尺寸不符时，彩色面板显示“彩色图不可用”和具体原因，深度与轨迹继续可用。
- 深度色带与渲染使用同一 `DEPTH_LUT`，读取 `float32` 米，`NaN`/非正为无效值；标注 0–8 m，≥8 m 使用上限颜色。
- 3D 图例标出起点、终点、当前位置和轨迹时间方向；拖动旋转、滚轮缩放，“重置视角”按当前可见轨迹与点云重新取景。
- 场景级 `failed_targets` 在失败详情中展开，保留原始 reason 与 exit code；样本的 RGB/深度帧数、发布状态和 exit code 位于当前样本详情。

必须通过静态 HTTP 服务访问；浏览器会拦截 `file://` 下的 `fetch()`。推荐用 `view.sh` 启动服务并自动打开浏览器：

```bash
# 远端：SSH 主机由 view.sh 内的 REMOTE_HOST="2a100" 决定
bash pipelines/scene2data/scripts/view.sh --remote \
  --config pipelines/scene2data/configs/zerowam.yaml

# 本地：只启动本地 preview_server.py，不涉及 SSH
bash pipelines/scene2data/scripts/view.sh --local \
  --config pipelines/scene2data/configs/base.yaml

# 只打印解析后的 URL
bash pipelines/scene2data/scripts/view.sh --remote \
  --config pipelines/scene2data/configs/zerowam.yaml --dry-run
```

模式开关只有 `--remote` 和 `--local`；`--host` 不再接受。远端主机是 `view.sh` 内的 `REMOTE_HOST="2a100"` 常量，需要换机器时只改这一行。`--local` 是未来本地采集、本地查看的接口，当前远端采集流程不使用。

`view.sh` 首选端口 `8765`（被占用时自动顺延），使用 `preview_server.py`（支持 `OPTIONS`/CORS 预检和 `Cache-Control: no-store`），避免 VS Code 内置浏览器等 webview 中 `fetch()` 预检返回 501。`--no-open` 不自动打开浏览器；本地模式直接服务 `dataset-dir` 与 `source-dir` 的公共父目录，远端模式通过 SSH 启动远端静态服务并建立本地端口转发。

也可以手动启动，但必须使用支持 CORS 预检的服务；`python3 -m http.server` 会对 `OPTIONS` 返回 501：

```bash
cd /inno/datasets
python3 pipelines/scene2data/tools/data_manager/preview_server.py \
  --directory . --port 8765
# 打开 http://localhost:8765/collected/InteriorGS/index.html
```

`3dgs.ply` 从源数据集场景根目录读取；HTTP 根目录必须同时覆盖数据集和源数据集，否则该层会显示不可用。页面默认选中第一个场景并自动加载该场景的 `3dgs.ply`。`index.html` 是构建时固定的快照：采集新增场景或修改 `preview_template.html` 后，都必须在存放数据的一侧重新运行 `preview_builder.py`；仅替换模板不会更新已有页面。远端查看需重新生成远端页面，再通过 `view.sh --remote` 打开。

## 失败恢复与部分样本

单个目标失败不再回滚整组数据：

- 离散任务每轮先执行 `run_rotate.sh` 原地旋转；旋转成功后才启动 Goal Sender 和 Data Saver，旋转失败单独记为 `rotation_failed`，不会写入 `failed_targets`；
- Goal Sender 使用两级无进展看门狗：目标发送后 `3s` 内到当前目标的净距离减少不足 `0.25m` 判定 `goal_no_motion`；已有进展后连续 `10s` 没有距离改善且速度接近静止判定 `goal_stalled`；两者均以退出码 `42` 结束当前目标；
- `group.sh` 立即停止当前轮次，只删除未完成样本（没有 `record.json(status=ok)` 的目录），保留之前成功样本，并以退出码 `7` 结束当前组；
- `scene.sh` 将部分组归档为 `partial`，继续处理后续组；场景有部分数据时退出码为 `1`，全部组失败且无数据时为 `2`；
- Data Saver 非零退出会写失败标记，组循环立即失败，不再空等 60 秒超时。

目标失败区域会写入场景的 `<scene>/states.json`（`failed_targets`）；下一次目标生成会跳过半径内的候选点，默认半径 `2m`。batch 重试复用冻结计划时不会重新生成目标，排除只在新的规划阶段生效。可用环境变量调整：`GOAL_NO_MOTION_TIMEOUT`（默认 `3.0s`）、`GOAL_STALL_TIMEOUT`（默认 `10.0s`）、`GOAL_MOVEMENT_EPS`（默认 `0.25m`）、`GOAL_PROGRESS_EPS`、`GOAL_STALL_SPEED`、`TARGET_EXCLUDE_RADIUS`。3s 分支按到当前目标的净接近距离判定，绕行或多航点导致长时间不接近但仍在运动的情况可能被提前判定；真实运行需记录误放弃率。

`partial` 场景重跑时会自动续采未完成组：只补采缺失目标，保留已有样本，目标编号接续；续采失败时状态保持 `partial`，可再次重试。续采完成前会校验整个场景的所有组，不会只补完一个组就标记 `finished`。同一次 dataset 运行内，`dataset.sh` 还会按 `SCENE_RETRY_BUDGET`（默认 `1`，`0` 关闭）自动重试 partial 或 failed 场景：partial 场景重新计算 `resume-info` 后续采；failed（退出码 `2`、0 样本）场景先清理空组目录，再重新生成目标采集，并保留 `failed_targets` 作为排除区域。预算耗尽后保持原状态并继续下一个场景。该重试是 scene 级重启，不是组内热重采样。batch 模式下 `partial` 组不会进入 `manifest.commit_group`，但数据保留在场景工作目录 `scenes/<scene_key>/` 供诊断；场景失败不自动重试。

未启用开阔区域硬过滤：诊断中成功目标 5 的 clearance 为 `0.525m`，低于失败目标 9 的 `0.594m`，固定阈值会误杀已知成功目标。

本方案的验收：全量 unittest `691` 项通过；自动重试只用 stub 验证，不启动 Docker/ROS。真实验收需至少在一个包含 partial 场景的采集运行中记录：首次失败到重试开始的延迟、每个成功样本的总耗时、`goal_no_motion` 与 `goal_stalled` 的比例，以及重试后成功的目标（误放弃）。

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

视频模块与采集模块使用独立运行环境和独立测试命令；采集测试必须使用上面的命令运行。

## 与视频模块的边界

- 采集模块不 import `pipelines/video2data/`，视频模块也不 import 本模块。
- 两者不共享 `configs/`、Python 环境、镜像或数据目录；只通过仓库根 `shared/sequence_data/` 的纯 NumPy 合同/reader/loader 对齐数据格式。
- 视频清洗仍使用 `pipelines/video2data/`、`pipelines/video2data/scripts/` 和根 `.venv`。
