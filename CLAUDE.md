# GS-Collection — 仓库理解总览

> 本文件是项目记忆入口(位于项目根,会话自动加载)。`src/scripts/` 与 `src/ros_ws/` 的模块细节直接写在本文件下半部;`src/tools/` 各子工具的细节存于其目录下的 `README.md`。**动手改某模块前,先按下方索引读对应内容。**

## 这是什么

基于 **3DGS(3D Gaussian Splatting)场景 + ROS 的无人机数据采集流水线**。
输入 InteriorGS 数据集(压缩的高斯点云室内场景),让无人机在场景中飞行,产出采集的轨迹与传感数据。

## 顶层入口:四个 `run_*.sh`

`src/scripts/run_*.sh` 是四个主流程入口,对应工作流四阶段,顶部是"配置项",逻辑委托给 `src/scripts/` 下的对应脚本:

- **`run_build.sh`** — 构建容器与 ROS 工作空间(gcopter、ros_utils 等)。
- **`run_preprocess.sh`** — 预处理:把原始 3DGS 场景加工成可采集/建图的形式(解压→去噪→体素化→建图)。
- **`run_generate.sh`** — 生成阶段(当前近乎占位,后续扩展,可能引入 torch)。
- **`run_collect.sh`** — 采集:在场景中按 任务组 × 执行 × 目标点 批量飞行采集。

## 分模块笔记索引(按需查阅：改哪个模块 → 读哪里)

- `src/scripts/` 各调度脚本 → 见本文件 [§ src/scripts 调度脚本详解](#srcscripts-调度脚本详解)。
- `src/ros_ws/gcopter` 轨迹优化与四旋翼仿真栈 → 见本文件 [§ src/ros_ws/gcopter 详解](#srcros_wsgcopter-详解)。
- `src/ros_ws/ros_utils` 渲染/点云/桥接/采集节点 → 见本文件 [§ src/ros_ws/ros_utils 详解](#srcros_wsros_utils-详解)。
- `src/tools/splat-transform_tools/` 点云加工(预处理核心) → 见该目录 `README.md`。
- `src/tools/targets_generator/` 飞行目标点生成 (含 `utils/` 共享模块) → 见该目录 `README.md`。
- `src/tools/data_manager/` 采集数据管理 → 见该目录 `README.md`。
- `src/tools/gs_metadata_generator/` 语义元数据/标注支线 → 见该目录 `README.md`。

## 顶层目录速览

- `src/scripts/` — 各阶段入口(`run_*.sh`/`config.sh`)与实现(`utils/`)。
- `src/tools/` — 独立工具(点云处理、目标点生成、数据管理、元数据生成)。
- `src/ros_ws/` — ROS 工作空间:`gcopter`(轨迹优化)、`ego-planner-v3`(规划)、`ros_utils`(渲染/桥接/采集)。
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
- `utils/build.sh` — 在容器内编译 ROS 工作空间(支持 `all` / `gcopter` / `ros-utils`)。

#### 预处理(`run_preprocess.sh` 用)
- `utils/preprocess.sh` — 四阶段预处理主流程:解压→去噪→体素化→建图。去噪走宿主机 `.venv`,解压/体素化走 splat-transform 容器。支持 `TARGET_SCENE_NAME` 指定单场景,`run_preprocess.sh --clean` 清理中间产物。
- `utils/splat-transform_tools.sh` — 点云工具统一调度入口(`decompress` / `voxelize`),转调 `src/tools/splat-transform_tools/`。

#### 采集(`run_collect.sh` 用)
- `utils/collect_dataset.sh` — 采集主入口,遍历数据集,含采集参数与 Unity 可视化配置。
- `utils/collect_group.sh` — 单个任务组的采集(检查 gcopter_node 等)。
- `utils/collect_scene.sh` — 单场景采集,负责临时目录清理。

#### ROS 节点启动(采集时并行拉起)
- `utils/gcopter.sh` — 启动 GCOPTER 轨迹优化节点(可传初始位姿)。
- `utils/gspc_publisher.sh` — 从 3DGS PLY 发布点云(带局部 LiDAR 模拟)。
- `utils/gsplat_renderer.sh` — 启动高斯渲染节点(第一/第三人称图像)。
- `utils/goal_sender.sh` — 发送目标点/朝向(调 `pub_goal.py` / `pub_yaw.py`)。
- `utils/tcp.sh` — 启动 ROS-TCP-Endpoint(与 Unity 桥接)。
- `utils/rviz.sh` — 启动 RViz 可视化。
- `utils/occ_map_publisher.sh` — 发布**未膨胀**占据栅格到 `/voxel_map_raw_vis`(读 `3dgs.occ`,latched 1Hz,供 RViz 对比膨胀前后差异)。

#### 数据落盘与管理
- `utils/data_saver.sh` — 保存采集图像/数据(调 `data_collection/data_saver.py`)。
- `utils/data_manager.sh` — 数据管理统一入口(`scan|move|update|organize|index|check`),转调 `src/tools/data_manager/`。

#### 目标点
- `utils/targets_generator.sh` — 目标点生成调度(nav 等模式),转调 `src/tools/targets_generator/`。

### 心智模型

采集时,多个 `utils/*.sh` 各拉起一个 ROS 节点(gcopter / renderer / gspc / tcp),`collect_*` 系列负责编排任务组与目标点、触发落盘。预处理则是一条较独立的离线加工链。所有 `run_*.sh` 入口通过 `config.sh` 统一管理参数,避免配置分散。

---

## src/ros_ws/gcopter 详解

> 一个独立的 catkin 工作空间(`src/` 下多个 ROS 包 + `build/` `devel/`)。
> 负责无人机的**轨迹生成/优化**与**仿真闭环**,采集时提供飞行控制。

### 定位

GCOPTER 是几何约束下的多旋翼轨迹优化框架。这里把它 + 一套四旋翼仿真/控制/可视化包组成完整闭环:给目标点 → 优化轨迹 → 仿真飞行 → 输出位姿。

### 包组成

- `gcopter` — 核心:轨迹优化器(主角)。
- `so3_quadrotor_simulator` — 四旋翼动力学仿真(SO3)。
- `so3_control` — SO3 姿态/位置控制器。
- `quadrotor_msgs` — 四旋翼相关自定义 ROS 消息。
- `odom_visualization` — 里程计/轨迹可视化(含 mesh)。
- `pose_utils` / `uav_utils` — 位姿与通用工具库。

### 在整体流程中的角色

采集时由 `src/scripts/utils/gcopter.sh` 启动。目标点由 `targets_generator` 生成、经 `goal_sender` 发布,gcopter 优化出轨迹,仿真+控制驱动无人机飞行,`odom_visualization` / RViz 呈现。

### 障碍地图与"膨胀障碍模型一致性"(重要)

`gcopter_node` 从 `.occ` 稠密占据栅格建规划地图(`voxel_map.hpp` / `voxel_dilater.hpp`)。为使规划器与 `targets_generator` 用**严格相同**的膨胀障碍模型:

- **采集流程加载预膨胀图 + 膨胀半径设 0**:`gcopter.sh` 传 `occ_file:=…/3dgs_inflated.occ`;`collect_sim.launch` 默认 `dilate_radius:=0.0` → `DilateRadius=0` 时 **gcopter 不再增长**,直接把预膨胀图当规划地图(与 targets_generator 通过 `utils/map_utils.load_occ_grid` 共读同一份 → 严格一致)。**无标志位**,靠 0 半径复用同一条 `dilate` 路径。
  - ⚠️ **关键**:`voxel_map.hpp` 的 `dilate(r<=0)` 已改为调用新增的 `computeSurf()` —— 只提取障碍表面 `surf`、不增长。否则 `surf` 为空 → SFC 走廊(`gcopter_node.cpp` 用 `getSurf` 喂 `sfc_gen::convexCover`)**无障碍约束,优化出的轨迹会穿墙**。这是"膨胀半径设 0"能成立的前提。
- **栅格相位严格对齐**:建图**直接沿用 `.occ` 的 origin 与 header resolution**,只按整数个体素外扩 margin(**不再把 origin `floor` 吸附到整数格**)。这样同一世界点在 gcopter 与 targets_generator 中落入同一体素,逐格一致。
- **膨胀半径唯一来源** = `run_preprocess.sh` 的 `INFLATE_RADIUS`(预处理阶段烘进 `3dgs_inflated.occ`);gcopter 采集时 `DilateRadius=0`,不再持有独立膨胀量。
- **可视化话题**:gcopter 只收 `occ_file`(膨胀图),发 `/gcopter/voxel_map_vis` 与 `/gcopter/voxel_map_inflated_vis` 两话题 —— 采集时两者**数据相同**(都是膨胀图)。**未膨胀原始图的可视化由独立节点** `ros_utils/src/data_collection/pub_occ_map.py` 实时发布到 `/voxel_map_raw_vis`(读 `3dgs.occ`,latched 1Hz;由 `scripts/utils/occ_map_publisher.sh` 在 `collect_group.sh` 的 `Occ-Map` tmux 窗口拉起)。`gcopter.rviz` 的 "occupancy_raw" 显示(默认开)已改指向 `/voxel_map_raw_vis`。

> 已删除 `config/gcopter_collect.yaml`:所有调参默认值本就内置于 `gcopter_node.cpp`(`nh_priv.param(name, var, default)`),`collect_sim.launch` 只传流程相关参数(`occ_file` / `DilateRadius` / `Init*`)。改调参在 cpp 默认值或 launch `<param>` 处。

> 注:`build/` `devel/` `logs/` `.catkin_tools/` 是编译产物(gitignore),真正源码在 `src/<包名>/`。**改了 cpp 需 `run_build.sh gcopter` 重编。**

---

## src/ros_ws/ros_utils 详解

> 一个独立 catkin 工作空间。承载采集所需的"感知与 IO"节点:高斯渲染出图、点云发布、Unity 桥接、数据落盘。

### 定位

gcopter 负责"怎么飞",ros_utils 负责"飞的时候看到什么、存下什么、跟谁通信"。是采集阶段的传感/IO 层。

### 包组成

- `gsplat_renderer` — 3DGS 高斯渲染节点,按无人机位姿渲染图像(第一/第三人称)。
  - `gsplat_renderer_ros.py`(在线 ROS 节点)、`gsplat_renderer_offline.py`(离线)、`renderer_params.yaml`(参数)。
- `gspc_publisher` — 从 3DGS PLY 发布点云,带**局部 LiDAR 模拟**(供规划/避障感知)。
- `data_collection` — 采集 IO 与若干独立 python 节点(均 `python3 直接跑`):`data_saver.py`(存图像/数据)、`pub_goal.py`(发目标点)、`pub_yaw.py`(发朝向)、`pub_occ_map.py`(读 `3dgs.occ` 实时发布**未膨胀**占据栅格到 `/voxel_map_raw_vis` 供 RViz;由 `scripts/utils/occ_map_publisher.sh` 拉起)。
- `ROS-TCP-Endpoint` — ROS ↔ Unity 的 WebSocket 桥接(第三方,Unity 侧可视化/交互用)。

### 在整体流程中的角色

采集时并行拉起:`gsplat_renderer`(出图)、`gspc_publisher`(出点云)、`tcp`(接 Unity)。无人机飞行中,renderer 渲染视角图像,`data_collection` 把图像与轨迹数据落盘,`data_manager` 工具随后整理。

> 注:`build/` `devel/` `logs/` `.catkin_tools/` 为编译产物,源码在 `src/<包名>/`。
