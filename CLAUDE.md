# GS-Collection — 仓库理解总览

> 本文件是项目记忆入口(位于项目根,会话自动加载)。`src/scripts/` 与 `src/ros_ws/` 的模块细节直接写在本文件下半部;`src/tools/` 各子工具的细节存于其目录下的 `README.md`。**动手改某模块前,先按下方索引读对应内容。**

## 这是什么

基于 **3DGS(3D Gaussian Splatting)场景 + ROS 的无人机数据采集流水线**。
输入 InteriorGS 数据集(压缩的高斯点云室内场景),让无人机在场景中飞行,产出采集的轨迹与传感数据。

## 顶层入口:四个 `run_*.sh`

`src/scripts/run_*.sh` 是四个主流程入口,对应工作流四阶段,顶部是"配置项",逻辑委托给 `src/scripts/` 下的对应脚本:

- **`run_build.sh`** — 构建容器与 ROS 工作空间（planner、ros_utils 等）。
- **`run_preprocess.sh`** — 预处理:把原始 3DGS 场景加工成可采集/建图的形式(解压→去噪→体素化→建图)。
- **`run_generate.sh`** — 生成阶段(当前近乎占位,后续扩展,可能引入 torch)。
- **`run_collect.sh`** — 采集:在场景中按 任务组 × 执行 × 目标点 批量飞行采集。

## 分模块笔记索引(按需查阅：改哪个模块 → 读哪里)

- `src/scripts/` 各调度脚本 → 见本文件 [§ src/scripts 调度脚本详解](#srcscripts-调度脚本详解)。
- `src/ros_ws/planner` 统一规划器 workspace (ego-planner-v3 + GCOPTER + 共享仿真栈) → 见该目录 `README.md` 及本文件 [§ planner 详解](#planner-详解)。
- `src/ros_ws/ros_utils` 渲染/点云/桥接/采集节点 → 见该目录 `README.md` 及本文件 [§ ros_utils 详解](#ros_utils-详解)。
- `src/tools/splat-transform_tools/` 点云加工(预处理核心) → 见该目录 `README.md`。
- `src/tools/targets_generator/` 飞行目标点生成 (含 `utils/` 共享模块) → 见该目录 `README.md`。
- `src/tools/data_manager/` 采集数据管理 → 见该目录 `README.md`。
- `src/tools/gs_metadata_generator/` 语义元数据/标注支线 → 见该目录 `README.md`。

## 顶层目录速览

- `src/scripts/` — 各阶段入口(`run_*.sh`/`config.sh`)与实现(`utils/`)。
- `src/tools/` — 独立工具(点云处理、目标点生成、数据管理、元数据生成)。
- `src/ros_ws/` — ROS 工作空间：`planner`（统一规划）、`ros_utils`（渲染/桥接/采集）。
- `Dockerfiles/` — 主 `Dockerfile`(ROS+采集)、`Dockerfile.splat-transform`(点云处理)。
- `datasets/` — 数据集(不入库),按 `InteriorGS_xxxx_yyyy/场景/` 组织。

## 容器架构(双镜像是必需,不能合并)

- **`gs-collection:latest`** — 主环境,绑定 **ROS Noetic → Ubuntu 20.04 (focal)**,采集/建图都在此。
- **`splat-transform`** — 专跑点云解压/体素化,基于较新系统 + GPU。

**为何不能合并**:splat-transform 的 GPU Dawn 原生模块要求 `GLIBC_2.32`,而 focal 锁死 2.31 不可升级 → 双镜像分立是物理约束,别再尝试合并。

两镜像均以宿主机用户身份运行(避免文件权限问题):
- `splat-transform` — `--user $(id -u):$(id -g)`。
- `gs-collection:latest` — `--user "${REAL_UID}:${REAL_GID}"`,并通过 `docker exec -u 0` 做一次 root 初始化(创建用户 home 目录、写入 `.bashrc`),解决解释器模块查找问题。

## Python 环境约定

- **预处理** (`run_preprocess.sh`) — 宿主机项目内 **`.venv`**(Python 3.10),由 `setup_venv.sh` 通过 **uv** 创建(numpy/scipy/openai/Pillow)。支持 `--force` 重建。
- **采集/生成** (`run_collect.sh` / `run_generate.sh`) — 在 **`gs-collection:latest` 容器内**运行,使用容器内 `/opt/diffrobot` venv(Python 3.10,装有 torch/gsplat/matplotlib/pandas/tqdm 等,见 Dockerfile 第 7 节)。**不依赖宿主机 `.venv`**。
- 两个 Python 环境独立,不要混用。

---

## src/scripts 调度脚本详解

> 各阶段的实际实现与调度层。`run_*.sh` 入口统一从 `config.sh` 加载参数,再调用 `utils/` 下的实现脚本。

### 目录结构

- **顶层** (`src/scripts/`): `run_*.sh`(入口)、`config.sh`(统一参数)、`container_*.sh`(容器)、`setup_venv.sh`(虚拟环境)
- **`utils/`**: 所有实现脚本(预处理、采集、ROS 节点启动、数据管理等)

### 角色定位

`src/scripts/` 是"胶水层":把 ROS 节点、Docker 容器、Python 工具串成完整流程。
多数脚本要么在 `gs-collection:latest` 容器内跑 ROS,要么在宿主机调度容器/工具。

### 配置中心: `config.sh`

所有 `run_*.sh` 统一从此加载参数,分为四组:
- **基础**: `DATASETS_DIR`、`DATASET_NAME`、`TARGET_SCENE_NAME`(可选,指定单场景)
- **预处理**: `SCENE_TYPE`、`MAX_JOBS`、`OCC_RESOLUTION`、`INFLATE_RADIUS`、`DENOISE_MAX_SIZE`
- **采集**: `TARGET_TYPE`、`TASK_GROUPS_NUM`、`EXECUTIONS_NUM`、`TARGETS_NUM`、`MAX_SCENES_NUM`、`UNITY_ENABLED`
- **生成**: (预留)

### 按功能分组

#### 环境准备
- `setup_venv.sh` — 用 `uv` 创建项目 `.venv`(Python 3.10),安装 numpy/scipy/openai/Pillow。支持 `--force` 重建。
- `container_create.sh` — 创建/启动 `gs-collection:latest` 容器(采集主环境)。
- `container_bash.sh` — 进入运行中的容器。
- `utils/build.sh` — 在容器内编译 ROS 工作空间（支持 `all` / `ego-planner` / `gcopter` / `ros-utils`），日志落盘到 `logs/building/`。

#### 预处理(`run_preprocess.sh` 用)
- `utils/preprocess.sh` — 四阶段预处理主流程:解压→去噪→体素化→建图。去噪走宿主机 `.venv`,解压/体素化走 splat-transform 容器。支持 `TARGET_SCENE_NAME` 指定单场景,`run_preprocess.sh --clean` 清理中间产物。
- `utils/splat-transform_tools.sh` — 点云工具统一调度入口(`decompress` / `voxelize`),转调 `src/tools/splat-transform_tools/`。

#### 采集(`run_collect.sh` 用)
- `utils/collect_dataset.sh` — 采集主入口,遍历数据集,含采集参数与 Unity 可视化配置。
- `utils/collect_group.sh` — 单个任务组的采集(检查 ego_planner_node 等)。
- `utils/collect_scene.sh` — 单场景采集,负责临时目录清理。

#### ROS 节点启动(采集时并行拉起)
- `utils/ego_planner.sh` — 启动 Ego-Planner v3 轨迹规划节点（连续任务，可传初始位姿）。
- `utils/gcopter.sh` — 启动 GCOPTER 轨迹规划节点（离散任务，加载预建体素地图）。
- `utils/gspc_publisher.sh` — 从 3DGS PLY 发布点云(带局部 LiDAR 模拟)。
- `utils/gsplat_renderer.sh` — 启动高斯渲染节点(第一/第三人称图像)。
- `utils/goal_sender.sh` — 发送目标点/朝向(调 `pub_goal.py` / `pub_yaw.py`)。
- `utils/tcp.sh` — 启动 ROS-TCP-Endpoint(与 Unity 桥接)。
- `utils/rviz.sh` — 启动 RViz 可视化。

#### 数据落盘与管理
- `utils/data_saver.sh` — 保存采集图像/数据(调 `data_collection/data_saver.py`)。
- `utils/data_manager.sh` — 数据管理统一入口(`scan|move|update|organize|index|check`),转调 `src/tools/data_manager/`。

#### 目标点
- `utils/targets_generator.sh` — 目标点生成调度(nav 等模式),转调 `src/tools/targets_generator/`。

### 心智模型

采集时,多个 `utils/*.sh` 各拉起一个 ROS 节点(ego-planner / renderer / gspc / tcp),`collect_*` 系列负责编排任务组与目标点、触发落盘。预处理则是一条较独立的离线加工链。所有 `run_*.sh` 入口通过 `config.sh` 统一管理参数,避免配置分散。

---

## planner 详解

> 单一 catkin workspace (`src/` 下 13 个包 + `build/` `devel/`)。
> 包含 **ego-planner-v3**（连续任务）和 **GCOPTER**（离散任务）两个规划器，以及共享的四旋翼仿真与工具链。

### 架构：双规划器 + 共享层

```
planner/src/
├── ego-planner-v3/       ← 连续任务：高频重规划，grid_map 实时建图
├── gcopter/              ← 离散任务：全局最优，预建 .occ 体素地图
└── utils/                ← 两个规划器共用的仿真 & 工具包
    ├── so3_control, so3_quadrotor_simulator  ← 仿真闭环
    ├── odom_visualization, perception_utils  ← RViz 可视化
    └── pose_utils, quadrotor_msgs, uav_utils ← 基础库
```

### 两个规划器对比

| | ego-planner-v3 | GCOPTER |
|---|---------------|---------|
| **适用场景** | 连续任务（目标点序列耦合） | 离散任务（目标点相互独立） |
| **建图方式** | `grid_map` LiDAR raycast 实时建图 | 预建 `.occ` 体素地图（全局） |
| **前端路径** | A* 拓扑路径搜索 | Informed-RRT* (OMPL) |
| **安全走廊** | 无 — 软约束避障罚函数 | SFC 硬约束（FIRI 凸膨胀 + shortCut） |
| **后端优化** | MINCO + {p,v} anchor point 罚函数 | MINCO + SFC 多面体硬约束 |
| **轨迹跟踪** | SO(3) 控制器 | SO(3) 控制器 + 微分平坦前馈 |

### 调度逻辑 (`collect_group.sh`)

```bash
if [ "$COLLECT_MODE" = "discrete" ]; then
    gcopter.sh     # 离散 → GCOPTER
else
    ego_planner.sh # 连续 → ego-planner-v3
fi
```

### ego-planner-v3 (plan_manage → 包名 `ego_planner`)

- **建图**: `plan_env/grid_map` — 从 LiDAR 点云(`/mid360/points`)实时构建 50×50×8m 局部占据栅格，raycast 更新，分辨率 0.1m
- **搜索**: `path_searching` — A* 拓扑路径搜索
- **优化**: `traj_opt` — MINCO 轨迹优化（L-BFGS），{p,v} anchor point 避障罚函数
- **FSM**: `plan_manage` — `INIT → WAIT_TARGET → GEN_NEW_TRAJ → EXEC_TRAJ → REPLAN_TRAJ → ...`
- **Launch**: `run_in_collect.launch` → `run_in_collect.xml` → `advanced_param_collect.xml` + `simulator.xml`
- **关键参数**: `max_vel=1.0`, `max_acc=1.0`, `max_ray_length=4.0`, `flight_type=1` (MANUAL_TARGET)

### GCOPTER

- **建图**: `voxel_map` — 从 `3dgs_inflated.occ` 加载全局占据栅格（预处理生成）
- **搜索**: `sfc_gen::planPath` — Informed-RRT* 全局路径
- **走廊**: `sfc_gen::convexCover` + `shortCut` — FIRI 凸膨胀，生成 SFC 多面体序列
- **优化**: `GCOPTER_PolytopeSFC` — MINCO + forwardP 变量消除硬约束
- **文件组织**: 仿 v3 拆分为 4 个 `.cpp` + 1 个 `.h`，命名空间 `namespace gcopter`:
  - `gcopter_node.cpp` — main() 入口
  - `gcopter_fsm.cpp` — init() + 回调 + 100Hz 状态机
  - `gcopter_planner.cpp` — RRT* → SFC → MINCO 规划流水线
  - `gcopter_traj_server.cpp` — 轨迹执行 + 可视化（FOV / goal / traj marker）
  - `gcopter_planner.h` — 类声明 + Config 结构体
- **Launch**: `run_in_collect.launch` → `run_in_collect.xml` → `advanced_param_collect.xml` + `simulator.xml`（与 v3 同名对齐）
- **关键参数**: `DilateRadius=0`（预膨胀图）、`TimeoutRRT=0.02`

### 共享仿真闭环

```
规划器 → /planning/pos_cmd → so3_control → so3_cmd → so3_quadrotor_simulator → odom 反馈
```

### 关键 Topic 映射（两个规划器统一接口）

| Topic | 方向 | 用途 |
|-------|------|------|
| `/uav_actions` | sub | 接收目标点（从 pub_goal.py） |
| `/mid360/points` | sub | LiDAR 点云（从 gspc_publisher） |
| `/drone_0_visual_slam/odom` | sub | 无人机里程计 |
| `/planning/pos_cmd` | pub | 位置指令（→ so3_control） |
| `/planning/yaw_cmd` | sub | 外部 yaw 指令（原地旋转） |
| `/traj_done` | pub | 目标到达信号 |
| `/goal_abandoned` | pub | 目标放弃信号 |

> 注：`build/` `devel/` `logs/` `.catkin_tools/` 是编译产物（gitignore），源码在 `src/`。**改 cpp 需 `run_build.sh` 重编。**
>
> 详细说明见 `src/ros_ws/planner/README.md`。

---

## ros_utils 详解

> 独立 catkin workspace。承载采集所需的"感知与 IO"：高斯渲染出图、点云发布、Unity 桥接、数据落盘。

### 定位

planner 负责"怎么飞"，ros_utils 负责"飞的时候看到什么、存下什么、跟谁通信"。是采集阶段的传感/IO 层。

### 包组成

- `gsplat_renderer` — 3DGS 高斯渲染节点，按无人机位姿渲染图像（非 catkin 包，Python 直接跑）。
- `gspc_publisher` — 从 3DGS PLY 发布点云，带局部 LiDAR 模拟（catkin 包）。
- `data_collection` — 采集 IO 脚本（Python 直接跑）：`pub_goal.py`、`pub_yaw.py`、`data_saver.py`。
- `ROS-TCP-Endpoint` — ROS ↔ Unity WebSocket 桥接（第三方 catkin 包）。

### 在整体流程中的角色

采集时并行拉起：`gsplat_renderer`(出图)、`gspc_publisher`(出点云)、`tcp`(接 Unity)。无人机飞行中，renderer 渲染视角图像，`data_collection` 把图像与轨迹数据落盘。

> 详细说明见 `src/ros_ws/ros_utils/README.md`。
