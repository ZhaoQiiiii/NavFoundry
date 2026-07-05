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

- **采集流程加载预膨胀图**:`gcopter.sh` 传 `occ_file:=…/3dgs_inflated.occ`;`collect_sim.launch` 默认 `pre_inflated:=true` → `PreInflated=true` 时 **跳过自膨胀 `dilate()`**,直接把预膨胀图当规划地图。(`PreInflated` 在 cpp 中默认 **false**,即独立/旧用法仍读原始图并自膨胀,行为不变。)
- **栅格相位严格对齐**:建图**直接沿用 `.occ` 的 origin 与 header resolution**,只按整数个体素外扩 margin(**不再把 origin `floor` 吸附到整数格**)。这样同一世界点在 gcopter 与 targets_generator 中落入同一体素,逐格一致。
- **膨胀半径唯一来源** = `run_preprocess.sh` 的 `INFLATE_RADIUS`(预处理阶段烘进 `3dgs_inflated.occ`),gcopter 不再持有独立的膨胀参数。

> 已删除 `config/gcopter_collect.yaml`:所有调参默认值本就内置于 `gcopter_node.cpp`(`nh_priv.param(name, var, default)`),`collect_sim.launch` 只传流程相关参数(`occ_file` / `PreInflated` / `Init*`)。改调参在 cpp 默认值或 launch `<param>` 处。

> 注:`build/` `devel/` `logs/` `.catkin_tools/` 是编译产物(gitignore),真正源码在 `src/<包名>/`。**改了 cpp 需 `run_build.sh gcopter` 重编。**
