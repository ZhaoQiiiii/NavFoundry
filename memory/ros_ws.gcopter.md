# src/ros_ws/gcopter — 轨迹优化与四旋翼仿真栈

> 一个独立的 catkin 工作空间(`src/` 下多个 ROS 包 + `build/` `devel/`)。
> 负责无人机的**轨迹生成/优化**与**仿真闭环**,采集时提供飞行控制。

## 定位

GCOPTER 是几何约束下的多旋翼轨迹优化框架。这里把它 + 一套四旋翼仿真/控制/可视化包组成完整闭环:给目标点 → 优化轨迹 → 仿真飞行 → 输出位姿。

## 包组成

- `gcopter` — 核心:轨迹优化器(主角)。
- `so3_quadrotor_simulator` — 四旋翼动力学仿真(SO3)。
- `so3_control` — SO3 姿态/位置控制器。
- `quadrotor_msgs` — 四旋翼相关自定义 ROS 消息。
- `odom_visualization` — 里程计/轨迹可视化(含 mesh)。
- `pose_utils` / `uav_utils` — 位姿与通用工具库。

## 在整体流程中的角色

采集时由 `src/scripts/gcopter.sh` 启动。目标点由 `targets_generator` 生成、经 `goal_sender` 发布,gcopter 优化出轨迹,仿真+控制驱动无人机飞行,`odom_visualization` / RViz 呈现。

## 障碍地图与"膨胀障碍模型一致性"(重要)

`gcopter_node` 从 `.occ` 稠密占据栅格建规划地图(`voxel_map.hpp` / `voxel_dilater.hpp`)。为使规划器与 `targets_generator` 用**严格相同**的膨胀障碍模型:

- **采集流程加载预膨胀图 + 膨胀半径设 0**:`gcopter.sh` 传 `occ_file:=…/3dgs_inflated.occ`;`collect_sim.launch` 默认 `dilate_radius:=0.0` → `DilateRadius=0` 时 **gcopter 不再增长**,直接把预膨胀图当规划地图(与 targets_generator 共读同一份 → 严格一致)。**无标志位**,靠 0 半径复用同一条 `dilate` 路径。
  - ⚠️ **关键**:`voxel_map.hpp` 的 `dilate(r<=0)` 已改为调用新增的 `computeSurf()` —— 只提取障碍表面 `surf`、不增长。否则 `surf` 为空 → SFC 走廊(`gcopter_node.cpp` 用 `getSurf` 喂 `sfc_gen::convexCover`)**无障碍约束,优化出的轨迹会穿墙**。这是"膨胀半径设 0"能成立的前提。
- **栅格相位严格对齐**:建图**直接沿用 `.occ` 的 origin 与 header resolution**,只按整数个体素外扩 margin(**不再把 origin `floor` 吸附到整数格**)。这样同一世界点在 gcopter 与 targets_generator 中落入同一体素,逐格一致。
- **膨胀半径唯一来源** = `run_preprocess.sh` 的 `INFLATE_RADIUS`(预处理阶段烘进 `3dgs_inflated.occ`);gcopter 采集时 `DilateRadius=0`,不再持有独立膨胀量。
- **可视化话题**:gcopter 只收 `occ_file`(膨胀图),发 `/gcopter/voxel_map_vis` 与 `/gcopter/voxel_map_inflated_vis` 两话题 —— 采集时两者**数据相同**(都是膨胀图)。**未膨胀原始图的可视化由独立节点** `ros_utils/src/data_collection/pub_occ_map.py` 实时发布到 `/voxel_map_raw_vis`(读 `3dgs.occ`,latched 1Hz;由 `scripts/occ_map_publisher.sh` 在 `collect_group.sh` 的 `Occ-Map` tmux 窗口拉起)。`gcopter.rviz` 的 "occupancy_raw" 显示(默认开)已改指向 `/voxel_map_raw_vis`。

> 已删除 `config/gcopter_collect.yaml`:所有调参默认值本就内置于 `gcopter_node.cpp`(`nh_priv.param(name, var, default)`),`collect_sim.launch` 只传流程相关参数(`occ_file` / `DilateRadius` / `Init*`)。改调参在 cpp 默认值或 launch `<param>` 处。

> 注:`build/` `devel/` `logs/` `.catkin_tools/` 是编译产物(gitignore),真正源码在 `src/<包名>/`。**改了 cpp 需 `run_build.sh gcopter` 重编。**
