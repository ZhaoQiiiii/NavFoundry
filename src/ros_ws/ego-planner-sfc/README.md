# ego-planner-sfc

> 以 ego-planner-v3 为主体,引入 GCOPTER 的几何工具(FIRI / VoxelMap / geo_utils),在每次重规划时**在线生成 SFC(Safe Flight Corridor,安全飞行走廊)**,作为 PolyTrajOptimizer 的软约束代价项——兼具全局引导与实时重规划能力。
>
> 已知问题清单见 [problem.md](problem.md)。原完整设计文档为仓库根目录 `solution.md`(已由本文精简取代)。

---

## 一、动机

| 维度 | ego-planner-v3 | gcopter | ego-planner-sfc(本仓库) |
|------|---------------|---------|----------------------|
| 地图 | 局部 LiDAR 实时建图(raycast) | 全局预膨胀 `.occ`,静态 | 二者兼有(双图层) |
| 前端 | densityEval 射线 + 局部 A* | 全局 RRT* | **全局图 A* → 在线 FIRI 走廊** |
| 避障 | ESDF 梯度软代价 | SFC 硬约束(变量消除) | ESDF 软代价 + **SFC 软代价(新增)** |
| 重规划 / 连续目标 | 支持 / 支持 | 不支持 / busy 时丢弃 goal | 支持 / 支持 |
| 全局最优性 | 无(U 型障碍会卡死) | 有 | 有(走廊提供全局引导) |

核心矛盾:v3 的射线前端是直线,绕不过 U 型障碍;gcopter 有全局性但无重规划、无法处理连续目标(采集任务中 orbit/roaming 等连续任务占多数)。融合方案取两者之长。

## 二、架构:双图层安全分层

```
┌──────────────────────┐      ┌──────────────────────────┐
│ 全局 SFC 图层(GlobalSfcMap) │      │ 局部 grid_map 图层         │
│ 输入: 3dgs_inflated.occ     │      │ 输入: LiDAR 点云(实时)      │
│ 每次重规划: A*→FIRI 走廊    │      │ raycast 建图 + ESDF        │
│ → SFC 代价项(前向引导)      │      │ → ESDF 代价 + checkCollision│
└──────────┬───────────┘      └──────────┬───────────────┘
           └────────────┬────────────────┘
                        ▼
           PolyTrajOptimizer (L-BFGS)
           cost = 光滑 + 可行性 + 时间 + ESDF(w=10000) + SFC(w=1000)
                        ▼
           poly_traj::Trajectory → traj_server(无感知)
```

- **SFC 是前向保证**:编码全局静态障碍,优化时把轨迹"拉入"安全走廊,提供绕行方向。
- **grid_map 是反向验证**:LiDAR 实时感知 + `checkCollision()` 安全监控,应对动态/未知障碍。
- 两者不切换、始终并存;SFC 生成失败自动回退纯 ESDF(v3 行为)。
- **膨胀半径统一**:`config.sh` 的 `INFLATE_RADIUS=0.3` 同时下发到预处理(生成 `3dgs_inflated.occ`)与运行时(`grid_map/obstacles_inflation`),三处安全边界对齐(SFC 多面体 / ESDF / checkCollision 均为真实表面 +0.3m)。

## 三、在线 SFC 流水线(每次 reboundReplan)

实现:`plan_env/src/global_sfc_map.cpp`,接线:`plan_manage/src/planner_manager.cpp`(reboundReplan 内)。

```
启动时: 读 3dgs_inflated.occ → 常驻 VoxelMap(gcopter_geo) + surf 障碍表面点
每次重规划(start_pt → final_goal):
  1. frontendAStar    全局膨胀图 3D A*(26 邻域,搜索窗口=起终点包围盒±margin,
                      nudgeToFree 端点容错,40 万节点上限)
  2. simplifyPath     line-of-sight 抽稀
  3. generateCorridor 逐段(步进 corridor_progress)取局部 surf(getSurfInBox)
                      → FIRI 凸膨胀 → gap 过渡多面体 → shortCut 删冗余
  4. setSfcCorridor(hPolys) + setUseSfc(true)   交给优化器
  5. publishCorridor  /sfc/mesh + /sfc/edge(GCOPTER 风格可视化)
  任一步失败 → setUseSfc(false),回退纯 ESDF
```

设计决策:
- **A* 而非 RRT\***:确定性、有界耗时;RRT* 的随机性在高频重规划下导致走廊逐帧抖动。
- **在线生成而非离线预生成**:旧方案(种子点网格 FIRI + sfc.bin 走廊图 + 图上 A*)已废弃——静态图质心 A* 会折返、单点 FIRI 多面体畸形、序数映射几何错位。`sfc_map.cpp` 仅保留 `buildPolytopeMarkers` 可视化工具函数。
- **复用 gcopter 几何工具**:`traj_opt/include/optimizer/gcopter_geo/` 下 `firi/geo_utils/quickhull/sdlp/voxel_map`;不引入其优化器(`gcopter.hpp`/`minco.hpp`)。

实时性预算(典型室内):SFC 净新增 15~35ms + 后端优化 20~50ms ≈ 单次规划 35~85ms,满足 10Hz 重规划。

## 四、优化器集成(当前为软约束,已决策升级硬约束)

`traj_opt/src/poly_traj_optimizer.cpp` 的 `sfcGradCostP`:对每个采样点,取对应多面体 `hPoly`(M×4 半空间,`a·x+b·y+c·z+d ≤ 0`),对每个违反的半平面 `d>0` 施加 `wei_sfc·d²` 二次罚,梯度 `2·wei_sfc·d·n`。作用于全轨迹(不限前 2/3)。

权重策略:`weight_sfc=1000 < weight_obstacle=10000`——SFC 是"引导",ESDF 是"安全底线",局部实时障碍必须能顶过走廊引导。

⚠️ **当前映射实现有误**(采样点按局部轨迹进度比例均匀映射到全程走廊,目标远于 horizon 时方向性错误),详见 [problem.md](problem.md) P1,待修。

> **已决策**:后续升级为 gcopter 式硬约束——中间 waypoint 经 `forwardP` 变量消除限制在相邻多面体交集内,连续采样点保留积分软罚;软约束路径保留为回退分支。实施步骤见 [problem.md §五](problem.md)(第 6–9 步)。

## 五、参数与脚本链

launch(`plan_manage/launch/collect_sim.launch`):

| 参数 | 默认 | 说明 |
|------|------|------|
| `sfc/enabled` / `sfc/occ_file` | false / 空 | 由 `ego_planner.sh` 检测 `output/3dgs_inflated.occ` 后传入 |
| `sfc/astar_search_margin` | 2.0 | A* 搜索窗口外扩(m) |
| `sfc/corridor_range` / `corridor_progress` | 3.0 / 3.0 | FIRI 局部 bbox 半径 / 走廊步进(m) |
| `optimization/weight_sfc` | 1000 | SFC 罚权重(代码缺省 -1,必须显式设置) |
| `grid_map/obstacles_inflation` | 0.3 | = `config.sh` 的 `INFLATE_RADIUS` |

脚本链:`config.sh(INFLATE_RADIUS)` → `collect_group.sh` → `ego_planner.sh`(检测 .occ、传 arg) → `collect_sim.launch`。预处理端由 `run_preprocess.sh` 体素化生成 `{scene}/output/3dgs_inflated.occ`,无独立 SFC 生成步骤。

可视化(RViz `default.rviz` 已配):`/sfc/mesh`(绿色半透明面片)、`/sfc/edge`(棱边),每次重规划自动替换。

## 六、接口兼容性

对采集流程完全透明:所有 ROS topic 不变(`/uav_actions`、`/planning/pos_cmd`、`/traj_done`、`/goal_abandoned` 等),`traj_server`/`pub_goal.py`/`data_saver.py` 无感知;SFC 未启用时行为与 ego-planner-v3 完全一致。

## 七、状态与待办

**架构决策(2026-07-16)**:采集环境为静态场景——**静态避障由全局 SFC 负责,动态避障/兜底由局部 grid_map 负责**(走廊不融合在线感知);基于重规划机制,**SFC 确定升级为硬约束**(gcopter `forwardP` 变量消除:waypoint 限制在相邻多面体交集内);运行时地图纯 LiDAR 在线构建。完整问题清单、一致性分析与 11 步实施方案见 [problem.md](problem.md)。

- ✅ GlobalSfcMap(loadOccMap / frontendAStar / generateCorridor / publishCorridor)
- ✅ planner_manager 接线 + 优化器 `sfcGradCostP` + 参数/脚本链 + 可视化
- ✅ 旧离线方案清理(`sfc_generator` 工具、sfc.bin、preprocess Stage 5)
- ⬜ 按 [problem.md §五](problem.md) 的 11 步方案执行:一行级修复 → H6 飞行抽查 → 源头对齐 → 启用 ESDF 软推离 → 软约束正确性 → 硬约束改造(forwardP) → 回退闭环 → unknown 分域 → 稳健性收尾 → 端到端 A/B 验证
