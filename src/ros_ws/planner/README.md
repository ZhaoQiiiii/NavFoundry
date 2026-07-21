# planner — 统一规划器工作空间

> 单一 catkin workspace，包含 **ego-planner-v3**（连续任务）和 **GCOPTER**（离散任务）两个规划器，以及共享的四旋翼仿真与工具链。

## 目录结构

```
planner/
├── src/
│   ├── ego-planner-v3/            ← ego-planner v3 规划器（连续任务）
│   │   ├── path_searching/        A* 前端路径搜索
│   │   ├── plan_env/              grid_map 局部占据栅格（LiDAR raycast）
│   │   ├── plan_manage/           主节点 + FSM 状态机 + traj_server（包名: ego_planner）
│   │   │   └── launch/            run_in_collect.launch → run_in_collect.xml → advanced_param_collect.xml + simulator.xml
│   │   ├── traj_opt/              MINCO 轨迹优化（L-BFGS）
│   │   └── traj_utils/            轨迹数据结构 + 可视化（goal_point 等）
│   ├── gcopter/                   ← GCOPTER 规划器（离散任务）
│   │   ├── src/                    仿 v3 拆分为 4 个 .cpp:
│   │   │   ├── gcopter_node.cpp         main() + 入口
│   │   │   ├── gcopter_fsm.cpp          init() + 回调 + 100Hz 状态机
│   │   │   ├── gcopter_planner.cpp      RRT* → SFC → MINCO 规划
│   │   │   └── gcopter_traj_server.cpp  轨迹执行 + 可视化
│   │   ├── include/                   13 个 .hpp + gcopter_planner.h (类声明 + Config)
│   │   └── launch/                    run_in_collect.launch + rviz.launch (与 v3 同名对齐)
│   │       └── include/               advanced_param_collect.xml, simulator.xml, run_in_collect.xml, default.rviz
│   └── utils/                     ← 共享仿真 & 工具包
│       ├── so3_control/           SO(3) 轨迹跟踪控制器
│       ├── so3_quadrotor_simulator/  四旋翼动力学仿真
│       ├── odom_visualization/    机器人 mesh + 历史航迹 RViz 显示
│       ├── perception_utils/      FOV 视锥可视化（深度摄像头建模，两个规划器共用）
│       ├── pose_utils/            姿态/四元数转换工具
│       ├── quadrotor_msgs/        PositionCommand 等 ROS 消息定义
│       └── uav_utils/             Eigen 几何工具（header-only）
├── build/
├── devel/
└── .catkin_tools/
```

## 两个规划器对比

| | ego-planner-v3 | GCOPTER |
|---|---------------|---------|
| **适用场景** | 连续任务（目标点序列耦合） | 离散任务（目标点相互独立） |
| **建图方式** | `grid_map` LiDAR raycast 实时建图 | 预建 `.occ` 体素地图（全局） |
| **前端路径** | A* 拓扑路径搜索 | Informed-RRT* (OMPL) |
| **安全走廊** | 无 — 软约束避障罚函数 | SFC 硬约束（FIRI 凸膨胀 + shortCut） |
| **后端优化** | MINCO + {p,v} anchor point 罚函数 | MINCO + SFC 多面体硬约束 |
| **碰撞检测** | 100Hz 实时检查 | 路径级（RRT* 状态校验）+ SFC 凸约束保证 |
| **轨迹跟踪** | SO(3) 控制器 | SO(3) 控制器 + 微分平坦前馈 |
| **优势** | 高频重规划，适应动态环境 | 全局最优，轨迹质量高 |
| **劣势** | 依赖实时点云，CPU 密集 | 需要预建地图，不支持动态障碍 |

## 在采集流程中的角色

`collect_group.sh` 根据 `COLLECT_MODE` 调度：
- **discrete** → 启动 GCOPTER：给目标 → RRT* 搜路 → SFC 建走廊 → MINCO 优化 → 全局最优轨迹 → 执行
- **continuous** → 启动 ego-planner-v3：给目标序列 → 逐个执行 → 边飞边重规划 → 连续感知

两个规划器输出相同接口（`/planning/pos_cmd`, `/traj_done`, `/goal_abandoned`），对上层采集脚本透明。

## 共享仿真闭环

```
planner (规划)          →  /planning/pos_cmd  →  so3_control (控制器)
                                                      ↓ so3_cmd
                                                 so3_quadrotor_simulator (动力学)
                                                      ↓ /drone_0_visual_slam/odom
odom_visualization (RViz) ←──────────────── odom 反馈
```
