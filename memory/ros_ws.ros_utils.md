# src/ros_ws/ros_utils — 渲染 / 点云 / 桥接 / 采集

> 一个独立 catkin 工作空间。承载采集所需的"感知与 IO"节点:高斯渲染出图、点云发布、Unity 桥接、数据落盘。

## 定位

gcopter 负责"怎么飞",ros_utils 负责"飞的时候看到什么、存下什么、跟谁通信"。是采集阶段的传感/IO 层。

## 包组成

- `gsplat_renderer` — 3DGS 高斯渲染节点,按无人机位姿渲染图像(第一/第三人称)。
  - `gsplat_renderer_ros.py`(在线 ROS 节点)、`gsplat_renderer_offline.py`(离线)、`renderer_params.yaml`(参数)。
- `gspc_publisher` — 从 3DGS PLY 发布点云,带**局部 LiDAR 模拟**(供规划/避障感知)。
- `data_collection` — 采集 IO 与若干独立 python 节点(均 `python3 直接跑`):`data_saver.py`(存图像/数据)、`pub_goal.py`(发目标点)、`pub_yaw.py`(发朝向)、`pub_occ_map.py`(读 `3dgs.occ` 实时发布**未膨胀**占据栅格到 `/voxel_map_raw_vis` 供 RViz;由 `scripts/occ_map_publisher.sh` 拉起)。
- `ROS-TCP-Endpoint` — ROS ↔ Unity 的 WebSocket 桥接(第三方,Unity 侧可视化/交互用)。

## 在整体流程中的角色

采集时并行拉起:`gsplat_renderer`(出图)、`gspc_publisher`(出点云)、`tcp`(接 Unity)。无人机飞行中,renderer 渲染视角图像,`data_collection` 把图像与轨迹数据落盘,`data_manager` 工具随后整理。

> 注:`build/` `devel/` `logs/` `.catkin_tools/` 为编译产物,源码在 `src/<包名>/`。
