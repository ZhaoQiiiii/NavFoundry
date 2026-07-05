# src/scripts/ — 调度脚本理解

> 各阶段的实际实现与调度层。`run_*.sh` 入口在配置好参数后,调用这里的脚本。

## 角色定位

`src/scripts/` 是"胶水层":把 ROS 节点、Docker 容器、Python 工具串成完整流程。
多数脚本要么在 `gs-collection:v1` 容器内跑 ROS,要么在宿主机调度容器/工具。

## 按功能分组

### 容器与构建
- `container_create.sh` — 创建/启动 `gs-collection:v1` 容器(采集主环境)。
- `container_bash.sh` — 进入运行中的容器(需与 create 保持一致)。
- `build.sh` — 在容器内编译 ROS 工作空间。

### 预处理(run_preprocess 用)
- `preprocess.sh` — 四阶段预处理主流程:解压→去噪→体素化→建图。去噪走宿主机 `.venv`,解压/体素化走 splat-transform 容器。
- `splat-transform_tools.sh` — 点云工具统一调度入口(`decompress` / `voxelize`),转调 `src/tools/splat-transform_tools/`。

### 采集(run_collect 用)
- `collect_dataset.sh` — 采集主入口,遍历数据集,含采集参数与 Unity 可视化配置。
- `collect_group.sh` — 单个任务组的采集(检查 gcopter_node 等)。
- `collect_scene.sh` — 单场景采集,负责临时目录清理。

### ROS 节点启动(采集时并行拉起)
- `gcopter.sh` — 启动 GCOPTER 轨迹优化节点(可传初始位姿)。
- `gspc_publisher.sh` — 从 3DGS PLY 发布点云(带局部 LiDAR 模拟)。
- `gsplat_renderer.sh` — 启动高斯渲染节点(第一/第三人称图像)。
- `goal_sender.sh` — 发送目标点/朝向(调 `pub_goal.py` / `pub_yaw.py`)。
- `tcp.sh` — 启动 ROS-TCP-Endpoint(与 Unity 桥接)。
- `rviz.sh` — 启动 RViz 可视化。

### 数据落盘与管理
- `data_saver.sh` — 保存采集图像/数据(调 `data_collection/data_saver.py`)。
- `data_manager.sh` — 数据管理统一入口(`scan|move|update|organize|index|check`),转调 `src/tools/data_manager/`。

### 目标点
- `targets_generator.sh` — 目标点生成调度(nav 等模式),转调 `src/tools/targets_generator/`。

## 心智模型

采集时,多个 `*.sh` 各拉起一个 ROS 节点(gcopter / renderer / gspc / tcp),`collect_*` 系列负责编排任务组与目标点、触发落盘。预处理则是一条较独立的离线加工链。
