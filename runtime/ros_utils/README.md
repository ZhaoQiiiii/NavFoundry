# ros_utils — 感知与 IO 工作空间

> 独立 catkin workspace。承载采集所需的"感知与 IO"节点：高斯渲染出图、点云发布、Unity 桥接、数据落盘。

## 目录结构

```
ros_utils/
├── src/                           ← catkin 源空间，只放 catkin 包
│   ├── gspc_publisher/            ← 3DGS 点云发布器（catkin 包）
│   │   ├── src/gspc_publisher_node.cpp 从 PLY 加载点云 + 局部 LiDAR 模拟
│   │   └── launch/                     gspc_publisher.launch
│   └── ROS-TCP-Endpoint/          ← ROS ↔ Unity WebSocket 桥接（第三方 catkin 包）
│       ├── src/ros_tcp_endpoint/       server.py + client.py
│       └── launch/endpoint.launch
├── scripts/                       ← 非 catkin 包的脚本节点（python3 直接跑）
│   ├── gsplat_renderer/           ← 3DGS 高斯渲染
│   │   ├── gsplat_renderer_ros.py     在线 ROS 节点：按无人机位姿渲染 RGB 图像
│   │   ├── gsplat_renderer_offline.py 离线渲染工具
│   │   └── renderer_params.yaml       渲染参数（分辨率、相机内参等）
│   └── data_collection/           ← 采集 IO 脚本
│       ├── pub_goal.py                发送目标点到 /goal_pos 或 /goals_list
│       ├── pub_yaw.py                 发送偏航参考到 /goal_yaw
│       └── data_saver.py              落盘：图像 + 轨迹数据
├── build/
├── devel/
└── .catkin_tools/
```

## 各模块详解

### gsplat_renderer — 高斯渲染（旧版）

基于 `gsplat` 库，从 3DGS PLY 场景按无人机实时位姿渲染 RGB 图像：
- 订阅 `/drone_0_visual_slam/odom` 获取无人机位姿
- 发布 `/camera0_gsplat/image/rgb`（前视 raw）、`/camera0_gsplat/image/rgb/compressed`（压缩）等多视角图像，遵循 image_transport 基话题 + 传输后缀命名约定
- 支持第一人称（FPV）和第三人称（chase）视角
- **采集流程已改用 RoboKit 的 `GsplatRender`**：`scripts/runtime/run_gsplat_render.sh` 启动 `gsplat-render:noetic` 容器，只发布 `/gsplat_render/camera0/{color,depth}/image`；本目录脚本保留作离线/参考实现

### gspc_publisher — 点云发布

从去噪后的 `3dgs_denoised.ply` 加载高斯点云，模拟 LiDAR 扫描：
- 发布 `/mid360/points`（PointCloud2），供规划器避障
- **局部 LiDAR 模拟**：以无人机为中心，半径 = `max_ray_length`（4m），裁剪出局部点云
- 使用 `leafPickFirst` 替代 VoxelGrid 质心降采样，避免体素偏移
- 由 `scripts/runtime/run_gspc_publisher.sh` 启动

### data_collection — 采集 IO

三个独立 Python 脚本，不依赖 catkin，由 goal_sender / data_saver shell 脚本调度：

| 脚本 | 发布 | 订阅 | 作用 |
|------|------|------|------|
| `pub_goal.py` | `/goal_pos` (PoseStamped) / `/goals_list` (Path) | `/super/fsm/traj_done`, `/super/fsm/goal_abandoned`, `/super/fsm/goal_adjusted` | 发送目标点，等待到达 |
| `pub_yaw.py` | `/goal_yaw` (QuaternionStamped) | - | 原地旋转朝向目标 |
| `data_saver.py` | - | `/gsplat_render/camera0/...` | 落盘前视 RGB/深度 + 轨迹数据 |

### ROS-TCP-Endpoint — Unity 桥接

第三方包，通过 WebSocket 将 ROS 话题桥接到 Unity 端做第三人称可视化。由 `scripts/runtime/run_tcp.sh` 启动（仅在 `UNITY_ENABLED=true` 时）。

## 在采集流程中的角色

ros_utils 是采集阶段的"五官+手脚"层：

```
gsplat_renderer    →  渲染图像（旧版；采集走 RoboKit GsplatRender）
gspc_publisher     →  发布点云（供规划器避障）
data_collection    →  发送目标 + 落盘数据（IO）
ROS-TCP-Endpoint   →  桥接 Unity（可视化）
```