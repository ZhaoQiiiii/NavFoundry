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

> 注:`build/` `devel/` `logs/` `.catkin_tools/` 是编译产物(gitignore),真正源码在 `src/<包名>/`。
