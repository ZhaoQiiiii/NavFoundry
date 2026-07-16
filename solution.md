# ego-planner-sfc 融合方案

> 创建日期: 2026-07-12
> 目标: 以 ego-planner-v3 为主体，引入 gcopter 的几何工具代码（FIRI、VoxelMap、geo_utils），在 PolyTrajOptimizer 中新增 SFC 约束代价项，使 ego-planner-sfc 兼具全局最优性与实时重规划能力。

---

## 一、背景与问题

### 1.1 现有规划器对比

| 维度 | ego-planner-v3 (当前 sfc) | gcopter |
|------|--------------------------|---------|
| **地图来源** | 局部 LiDAR 点云实时建图 (raycast) | 全局预膨胀 `.occ` 体素地图 |
| **前端路径** | A* 在局部 grid_map 上搜索 | RRT 在全局体素地图上搜索 |
| **避障方式** | 梯度优化 + 软约束 (ESDF 碰撞代价) | SFC 凸多面体硬约束 |
| **轨迹优化** | MINCO 5 阶多项式 (L-BFGS) | MINCO 5 阶多项式 (L-BFGS) |
| **重规划** | 支持 (100Hz 碰撞检测 + 动态重规划) | 不支持 (单次规划) |
| **动态避障** | 支持 (新点云 → 重规划) | 不支持 |
| **全局最优** | 无 (只有局部地图) | 有 (全局地图 + SFC) |
| **连续目标** | FSM 天然支持 (WAIT_TARGET 循环) | 简单 FSM，busy 时忽略新 goal |
| **离散目标** | 可用 | 可用 (但无重规划) |

### 1.2 任务类型分类

来自 `src/scripts/utils/collect_dataset.sh:22-24`：

```bash
DISCRETE_TASKS="point object"   # 各目标点相互独立
# 其余均为连续任务: orbit, pattern, roaming, tracking, traverse, aerobatic, bypass
```

- **离散任务** (`collect_group.sh:249-382`): 逐目标循环 —— 发单个 goal → 等到达 → 存数据 → 下一个。各目标互不依赖。
- **连续任务** (`collect_group.sh:182-247`): goal_sender 以 `--continuous` 模式一次性读取全部目标点 (`pub_goal.py run_continuous()`)，顺序发送，到达一个立即发下一个。目标间有时序耦合。

### 1.3 核心矛盾

- **gcopter 对连续任务失效**：FSM 仅 INIT→WAIT_GOAL→PLAN→EXECUTE，收到 goal 时若正执行会直接忽略。连续任务中 goal_sender 到达第一个目标后立即发送第二个，gcopter 错过 → 流程卡死
- **ego-planner-v3 缺乏全局性**：FSM 天然支持 WAIT_TARGET 循环，可处理连续目标，但前端路径靠 density evaluation（射线评估），无全局障碍信息 → U 型障碍物后方目标无法到达

### 1.4 ego-planner-sfc 当前状态

**与 ego-planner-v3 完全相同**，`gcopter.hpp` 在 traj_opt 中被完全注释掉，零 SFC 集成。`map_interface/` 包存在但未参与规划。

---

## 二、方案总览

### 2.1 核心思路

**以 ego-planner-v3 为主体，从 gcopter 仅引入几何工具代码（FIRI、VoxelMap、geo_utils），在 PolyTrajOptimizer 中新增 SFC 约束代价项。**

```
┌─────────────────────────────────────────────────────────────┐
│                    ego-planner-sfc (融合后)                   │
│                                                              │
│  ┌──────────────────┐    ┌──────────────────────────────┐   │
│  │  全局 SFC 图层     │    │    局部 grid_map 图层         │   │
│  │  (预计算, 静态)    │    │    (实时 LiDAR, 始终运行)     │   │
│  │                    │    │                              │   │
│  │  • 加载 scene_sfc  │    │  • raycast 更新 (始终运行)    │   │
│  │  • 凸多面体图      │    │  • ESDF 维护 (始终运行)       │   │
│  │  • A* 图搜索走廊   │    │  • checkCollision() 安全监控  │   │
│  │  • 提供 SFC 代价   │    │  • 膨胀系数 = 0 (地图已预膨胀) │   │
│  └────────┬─────────┘    └────────────┬─────────────────┘   │
│           │                           │                      │
│           │   前向保证                  │   反向验证            │
│           ▼                           ▼                      │
│         ┌─────────────────────────────────────┐              │
│         │      PolyTrajOptimizer (改造后)      │              │
│         │  代价 = 光滑性 + 可行性 + 时间       │              │
│         │       + ESDF 障碍物代价 (保留)       │              │
│         │       + SFC 边界代价 (新增) ★        │              │
│         │  → 输出: poly_traj::Trajectory       │              │
│         │  → TrajServer 直接消费，无格式转换    │              │
│         └─────────────────────────────────────┘              │
│                                                              │
│  SFC 已编码全局静态障碍物信息，grid_map 不再加载 .occ         │
│  grid_map 仅依赖 LiDAR 点云，膨胀系数 = 0 (与预膨胀一致)     │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 SFC + grid_map 的分工

两者不是"切换"关系，而是**安全分层**：

| 组件 | 职责 | 始终运行？ |
|------|------|----------|
| SFC 图层 | `GEN_NEW_TRAJ` 时提供 SFC 代价项，引导轨迹保持在全局最优走廊内 | ✅ |
| grid_map | LiDAR 点云建图 + `checkCollision()` 安全监控，膨胀系数 = 0（与预膨胀地图一致） | ✅ |

- **SFC 是前向保证**：优化时 SFC 代价项将轨迹"拉入"预计算的安全走廊。SFC 已编码了全局静态障碍物信息
- **grid_map 是反向验证**：`checkCollision()` 用 LiDAR 点云验证轨迹安全，膨胀系数 = 0 避免二次膨胀，与 SFC 的预膨胀地图保持一致
- grid_map 不需要加载 `.occ`，SFC 和 LiDAR 各自覆盖了静态/动态两个维度
- 不需要任何 flag 来切换 SFC 和 grid_map

### 2.3 与 gcopter 的代码关系

| gcopter 文件 | 引入 ego-planner-sfc？ | 用途 |
|-------------|---------------------|------|
| `firi.hpp` | ✅ 是 | 预计算工具：凸多面体膨胀 |
| `voxel_map.hpp` | ✅ 是 | 预计算工具：加载 `.occ` 用于 SFC 生成 |
| `voxel_dilater.hpp` | ✅ 是 | voxel_map 依赖 |
| `geo_utils.hpp` | ✅ 是 | 多面体相交测试 (overlap)，邻接图构建 |
| `sdlp.hpp` | ✅ 是 | FIRI 的 MVIE 线性规划依赖 |
| `quickhull.hpp` | ✅ 是 | geo_utils 顶点枚举依赖 |
| `minco.hpp` | ❌ 不引入 | gcopter 的 MINCO 实现，ego-planner 已有自己的 |
| `flatness.hpp` | ❌ 不引入 | gcopter 的物理约束，ego-planner 用 vel/acc/jerk 约束 |
| `gcopter.hpp` | ❌ 不引入 | GCOPTER_PolytopeSFC 整机，不需要 |
| `sfc_gen.hpp` | ❌ 不引入 | RRT + convexCover，预计算工具用 FIRI 替代 |
| `trajectory.hpp` | ❌ 不引入 | gcopter 的 Trajectory<5>，不需要 |

**关键点**：ego-planner-sfc **不引入 gcopter 的优化器**，只在现有的 PolyTrajOptimizer 中新增一个 SFC 代价项。输出仍然是 `poly_traj::Trajectory`，TrajServer 无感知。gcopter 的几何工具仅用于**预计算阶段**（生成 sfc.bin），运行时只依赖 SfcMap 和 grid_map。

### 2.4 向后兼容

- `sfc/enabled` 默认 `false`，未生成 SFC 时自动退化为纯局部规划（当前 ego-planner-v3 行为）
- 所有现有 launch 文件无需修改即可工作
- 离线 SFC 生成是可选步骤，跳过时系统行为与当前完全一致

---

## 三、三个规划器的本质区别与计算耗时对比

### 3.1 核心差异

| 维度 | ego-planner-v3 | gcopter | ego-planner-sfc (融合) |
|------|---------------|---------|----------------------|
| **地图** | 局部滚动 grid_map，raycast 实时更新 | 全局 VoxelMap，启动加载 .occ | 同 v3 的 grid_map (LiDAR 碰撞检测，膨胀系数=0) + 预计算 SFC 图层 |
| **前端路径搜索** | A* 在局部 ESDF 上 | RRT 在全局体素地图上 | **无在线 RRT**，预计算 SFC 图上 A* 搜索走廊链 (~0.3ms) |
| **障碍约束** | ESDF 梯度软代价 (权重 10000) | SFC 多面体硬约束 (优化变量在凸组合内) | ESDF 软代价 (保留) + **SFC 边界软代价 (新增)**，L-BFGS 联合优化 |
| **优化器** | PolyTrajOptimizer (L-BFGS) | GCOPTER_PolytopeSFC (L-BFGS) | **PolyTrajOptimizer (不变)**，仅新增代价项 |
| **输出格式** | poly_traj::Trajectory | gcopter::Trajectory<5> | poly_traj::Trajectory (原生，无转换) |
| **重规划** | 支持 | 不支持 | 支持 (FSM 保留) |
| **连续目标** | FSM 天然支持 | 不支持 | FSM 天然支持 |
| **离线预计算** | 无 | 无 | 需要 (每场景 ~1-2s) |

### 3.2 计算耗时对比

| 阶段 | ego-planner-v3 | gcopter | ego-planner-sfc |
|------|---------------|---------|-----------------|
| **启动加载** | 0 | ~50-200ms (.occ → VoxelMap) | ~10-50ms (sfc.bin) |
| **前端路径** | ~1-5ms (A* 在局部 grid_map) | ~20ms (RRT) + ~5-20ms (convexCover) | **~0.2ms** (locatePoint ×2) + **~0.3ms** (A* 在 SFC 图) |
| **轨迹优化** | ~5-50ms (ESDF + 光滑 + 可行性) | ~10-50ms (SFC 硬约束) | ~5-50ms (同 v3 + SFC 代价项增量 ~0.1ms) |
| **单次规划总计** | **~10-75ms** | **~35-90ms** | **~10-56ms** |
| **重规划** | ~10-75ms | 不支持 | ~10-56ms (重搜 SFC 走廊 + 重优化) |

### 3.3 同场景行为差异

| 场景 | ego-planner-v3 | gcopter | ego-planner-sfc |
|------|---------------|---------|-----------------|
| U 型障碍物，目标在后方 | A* 看不到绕行路径 → 失败或反复重规划 | RRT 找到绕行路径 → 成功 | SFC 走廊链绕过 U 型 → A* 找到 → SFC 代价引导优化成功 |
| 简单直线目标 | A* 直连 → 成功 | RRT 直连 → 成功 | 正常 |
| 动态障碍物突然出现 | ESDF 更新 → 重规划绕开 | 无法处理 | grid_map 检测碰撞 → 重搜 SFC 替代走廊；未来：PolyTrajOptimizer 局部微调 |

---

## 四、FIRI 算法在全局 SFC 生成中的用法

### 4.1 FIRI 接口

来自 gcopter 的 `firi.hpp`：

```cpp
bool firi(const Eigen::MatrixX4d &bd,      // 全局 bounding box (6×4，6 个半平面)
          const Eigen::Matrix3Xd &pc,       // 附近障碍物表面点 (3×N)
          const Eigen::Vector3d &a,         // 线段起点 (必须在 bd 内)
          const Eigen::Vector3d &b,         // 线段终点 (必须在 bd 内)
          Eigen::MatrixX4d &hPoly,          // 输出: M×4 半空间矩阵
          const int iterations = 4,
          const double epsilon = 1.0e-6)
```

每行 `[h0, h1, h2, h3]` 表示约束平面：**h0·x + h1·y + h2·z + h3 ≤ 0**。

内部原理：迭代 4 轮，每轮将当前椭球变换到单位球空间 → 找最近违反约束的障碍物/边界 → 添加分离平面 → 重新拟合 MVIE（最大体积内接椭球）。

### 4.2 全局 SFC 预计算策略：种子点膨胀

在自由空间中放置 3D 网格种子点（步长 ~2m），对每个种子点 `p_seed`，用一对极近但不同的点调用 FIRI：

```
a = p_seed
b = p_seed + (0.01, 0, 0)   // 沿 x 轴微小偏移，避免 FIRI 内部叉积除零
firi(bd, nearby_surf_points, a, b, hPoly)
```

> **为什么不能 `a == b`**：FIRI 内部第 330 行有 `(fwd_a - pc).cross(fwd_b - pc).normalized()`。若 `a == b`，叉积为零 → NaN。两点间距 1cm 对多面体结果无影响，但保证数值稳定。

FIRI 从 p_seed 处的单位球 MVIE 开始向外膨胀到被障碍物和边界"夹紧"，输出该种子点处的最大无碰凸多面体。

**优势**：系统化覆盖自由空间，不依赖随机采样；每个种子点的膨胀可并行。

**障碍表面点获取**：`VoxelMap::getSurf()` 返回膨胀后占据体素的"外壳"体素坐标。全部 surf 点载入 KD-tree，每次调用 FIRI 时只查询该种子点附近（如 7m 半径内）的子集作为 `pc`。

### 4.3 预计算工具

使用 **C++ CLI 程序**（非 Python），直接调用 gcopter 的 FIRI、VoxelMap 等 C++ 头文件库：

```bash
./sfc_generate --occ 3dgs_inflated.occ --output sfc.bin --seed-step 2.0
```

流程：
1. 加载 `3dgs_inflated.occ` → VoxelMap
2. 提取全部障碍物表面点 → KD-tree
3. 在自由空间中放置种子点网格 → 调用 FIRI 膨胀
4. 冗余裁剪（带连通性检查，见 §5.2）
5. 覆盖率验证（随机采样 5000 点，目标 > 95%）
6. 构建邻接图（AABB 预筛选 + overlap 精确检测）
7. 序列化 sfc.bin

---

## 五、全局 SFC 地图如何保证全面覆盖

### 5.1 输入数据

使用 **膨胀体素地图** `3dgs_inflated.occ`（`OCC_RESOLUTION=0.1m`，`INFLATE_RADIUS=0.3m`，由 `run_preprocess.sh` 的体素化步骤生成）。SFC 多面体在其**补集（自由空间）**中生长，天然保证膨胀间距。

### 5.2 覆盖方法

```
Step 1: 加载 3dgs_inflated.occ → VoxelMap
Step 2: 提取障碍物表面点 (VoxelMap::getSurf) → KD-tree
Step 3: 在自由空间中放置 3D 网格种子点 (步长 = 2m)
        - 过滤: 丢弃占据体素中的种子点
Step 4: 对每个有效种子点，调用 FIRI 膨胀凸多面体
Step 5: 冗余裁剪 (贪心):
        - 按多面体体积降序排列
        - 对每个候选移除的多面体，检查它是否是其邻居间的 articulation point:
            → 若是 (移除会导致邻居不连通) → 保留
            → 若不是 → 可以安全移除
Step 6: 覆盖率验证:
        - 在自由空间中随机采样 5000 个点
        - 测试每个点是否至少被一个多面体包含
        - 若覆盖率 < 95% → 减小步长 (如 1.5m) → 重新生成
Step 7: 构建邻接图 (AABB 预筛选 + geo_utils::overlap 精确检测)
Step 8: 序列化 sfc.bin
```

### 5.3 为什么种子网格能保证高覆盖率

- **种子点均匀分布**：2m 步长在 20m×20m×4m 典型室内场景中产生 ~200 个种子点
- **FIRI 向外膨胀**：每个种子点处的 MVIE 从单位球开始向外膨胀，直到被四面八方障碍物夹紧 → 每个多面体都尽可能大
- **相邻种子点的多面体彼此重叠**：相邻种子间距 2m，而典型室内走廊宽度 > 3m，相邻多面体必然大量重叠 → 不留盲区
- **边界处理**：场景 AABB 约束多面体不超出边界

### 5.4 盲区处理

- 覆盖率验证步骤检测到盲区时，自动在盲区中补充种子点
- 运行时若 odom/goal 落入盲区（极罕见），`locatePoint()` 返回最近多面体 + 优化器退化为纯 ESDF 代价

---

## 六、运行时 SFC 图搜索

### 6.1 给定 odom 和目标点后的完整流程

```
输入: odom_pos (Eigen::Vector3d), goal_pos (Eigen::Vector3d)

1. 定位起止点 (成员查询, 非投影)
   start_poly_id = sfc_map.locatePoint(odom_pos)
   goal_poly_id  = sfc_map.locatePoint(goal_pos)

2. A* 图搜索
   corridor_ids = sfc_map.findCorridor(start_poly_id, goal_poly_id)

3. 提取走廊约束
   hPolys = [sfc_map.polyhedra[id].hPoly for id in corridor_ids]

4. 将 hPolys 传入 PolyTrajOptimizer (作为新增 SFC 代价项的数据源)
   → cost_total = ... + w_sfc * cost_sfc(ctrl_pts, hPolys)
   → L-BFGS 优化 → poly_traj::Trajectory (原生格式)
```

### 6.2 locatePoint 的实现：成员查询，非投影

对于一个查询点 `p = (x, y, z)` 和候选多面体 `hPoly`（M×4 半空间矩阵）：

```
判定 p 是否在多面体内:
  for i in 0..M-1:
      if hPoly(i,0)*x + hPoly(i,1)*y + hPoly(i,2)*z + hPoly(i,3) > ε:
          return false
  return true
```

定位流程：
1. 计算 p 落入哪个空间索引网格 cell
2. 取出该 cell 中的候选多面体 ID 列表
3. 对每个候选做半空间成员测试，找到第一个包含 p 的多面体 → 返回其 ID
4. 若全不包含 → 返回 center 距 p 最近的多面体 ID（不修改 p 的坐标）

### 6.3 findCorridor 的实现 (A\*)

Heuristic：
```
h(poly_id) = || center(poly_id) - goal_pos ||
```

多面体中心到目标点的欧氏距离，admissible（三角形不等式保证），A\* 最优。边权 = 两多面体中心欧氏距离。

效果：200 节点图探索 ~20-50 节点，~0.3ms。大场景 (50m×50m, ~1250 节点)：~1-2ms。

### 6.4 边界回退

| 情况 | 处理 |
|------|------|
| start/goal 在盲区 | locatePoint 返回最近多面体，正常搜索 |
| 图搜索无路径 | 退化为 A* + 纯 ESDF 代价（当前 v3 行为） |
| SFC 走廊链长度 > 0 | ESDF + SFC 联合代价优化 |
| 优化失败 | 退化为纯 ESDF 代价 |
| 目标在占据空间 | `mondifyInCollisionFinalGoal` 回退或 `/goal_abandoned` |

---

## 七、SFC 约束代价项设计（新增到 PolyTrajOptimizer）

### 7.1 代价函数

对每个约束点（控制点）`p_i`，找到它在走廊链中对应的多面体 `hPoly[k]`：

```
cost_sfc(p, hPoly):
  for each half-plane j in hPoly:
      d_j = hPoly(j,0)*p.x + hPoly(j,1)*p.y + hPoly(j,2)*p.z + hPoly(j,3)
      if d_j > 0:  // 点在半平面外侧 (违反约束)
          cost += d_j²
          grad += 2 * d_j * hPoly.row(j).head<3>()
  return cost, grad
```

与现有 `obstacleGradCostP` 结构一致（逐控制点计算代价+梯度），L-BFGS 优化框架无需修改。

### 7.2 权重策略

SFC 代价权重 `w_sfc` 应**小于** ESDF 障碍物代价权重 `w_obs`（10000），原因：
- SFC 是"引导"，提供全局方向
- ESDF 是"安全底线"，必须推开局部障碍物
- 建议 `w_sfc = 1000`，约为 `w_obs` 的 1/10

### 7.3 约束点的来源与序数比例映射

**约束点的生成链**（所有值均为默认配置下的典型值）：

```
max_vel = 1.0 m/s                              ← 最大飞行速度
  ↓
planning_horizen_ = max(3×max_vel, 6.0) = 6m   ← 一次规划看 6m 远
  ↓
polyTraj_piece_length = planning_horizen_ / 6  = 1m  ← 每段轨迹 1m 长
  ↓
在 6m horizon 上每隔 1m 采一个 waypoint → 7 个 waypoints → piece_num = 7-1 = 6 段
  ↓
CPsNumPerPiece = 5                             ← 每段内插 5 个约束点
  ↓
约束点总数 ≈ 5 × (6-1) = 25 个，沿轨迹均匀有序分布
```

**初始路径的生成**（density evaluation，密度评估）：从起点向目标方向发射一族射线（~20 条，呈椭圆锥形扇面），对每条射线用 ESDF 评估安全分数——沿途各采样点距离障碍物越远分越高，选安全分最高的射线，沿其每隔 ~1m 采 waypoints。这不是 RRT 也不是 A\*——射线是直的，不能绕过障碍物。这正是 SFC 要弥补的缺陷：SFC 走廊链能告诉优化器绕过 U 型障碍物的路径，而射线做不到。

| 参数 | 控制什么 | 链条中的位置 |
|------|---------|------------|
| `max_vel` | 飞多快 | → 决定 `planning_horizen_`（越快要看越远） |
| `planning_horizen_` | 看多远 | → 决定路径总长 → waypoints 个数 |
| `polyTraj_piece_length` | 段多长 | → 决定每段轨迹物理长度 → `piece_num` |
| `CPsNumPerPiece` | 每段几个检测点 | → 决定约束点密度 |

**序数比例映射**：约束点沿轨迹有序（从起点到终点），SFC 多面体也沿走廊链有序。按序号比例分配：

```
约束点 cp_i (共 N 个) → 多面体 P_{floor(i × K / N)}  (共 K 个)
```

例如 N=25, K=5：cp_0~4 → P_0, cp_5~9 → P_1, ..., cp_20~24 → P_4。无需计算距离，确定性强，零开销。

---

## 八、碰撞检测：统一膨胀半径

### 8.1 方案

grid_map **不需要加载 `.occ`**，仅依赖 LiDAR 点云做实时感知。SFC 从 `3dgs_inflated.occ`（预膨胀 `INFLATE_RADIUS=0.3m`）生成，grid_map 使用**相同膨胀半径**以保证安全裕度一致。

核心逻辑：SFC 在膨胀体素**补集**中生长 → 多面体边界天然 = 真实障碍物表面 + `INFLATE_RADIUS`。grid_map 的 `obstacles_inflation` 设为**相同值**，ESDF 距离场和 `checkCollision()` 也在同一裕度上判断安全。

```xml
<!-- collect_sim.launch -->
<param name="grid_map/obstacles_inflation" value="0.3"/>  <!-- 与 INFLATE_RADIUS 一致 -->
```

**为何必须一致？** 假设 `obstacles_inflation` = 0（不膨胀），而 SFC 多面体自带 0.3m 膨胀裕度：

- SFC 代价把轨迹往距真实表面 0.3m 外的走廊"拉"
- ESDF 梯度允许轨迹贴到真实表面为止
- 两个代价项互相矛盾，SFC 引导力被 ESDF 削弱

统一为 0.3m 后，三个子系统的安全边界对齐：

| 组件 | 有效边界 | 来源 |
|------|---------|------|
| SFC 多面体 | 距真实表面 +0.3m | 预计算（FIRI 在膨胀体素补集中生长） |
| grid_map ESDF | 距真实表面 +0.3m | 运行时（LiDAR raycast + 体素膨胀） |
| checkCollision | 距真实表面 +0.3m | 运行时（`getInflateOccupancy`） |

### 8.2 膨胀系数的作用

`obstacles_inflation`（单位：米）从 launch 参数加载后，经过一次转换和一次直接使用，两种方式生效：

```
mp_.resolution_ = max(mp_.obstacles_inflation_ / 3, 0.1);   // 分辨率，不低于 0.1m
mp_.inf_grid_   = ceil((mp_.obstacles_inflation_ - 1e-5) / mp_.resolution_);  // 扩散圈数
```

**÷3 的含义**：开发者规定膨胀圈数 `inf_grid_` 最多 3 圈（计算量限制）。由 `inf_grid_ = ceil(inflation / resolution)`，要保证 ≤ 3 就需要 `resolution ≥ inflation / 3`。0.1m 是精度下限。

| `inflation` | `inflation / 3` | `max(..., 0.1)` | 实际 `resolution` | `inf_grid_` |
|-------------|-----------------|-----------------|-------------------|-------------|
| 0 | 0 | 0.1 | **0.1m** | **0** |
| 0.1 | 0.033 | 0.1 | **0.1m** | **1** |
| 0.3 | 0.1 | 0.1 | **0.1m** | **3** |
| 1.0 | 0.333 | 0.333 | **0.333m** | **3** |

统一设为 0.3m 时，两种生效方式：

| 方式 | 生效位置 | `inflation=0.3` 时 |
|------|---------|-------------------|
| 体素扩散 | `changeInfBuf()`：被占体素向 `[-inf_grid, +inf_grid]` 邻域逐体素 +1 | `inf_grid_=3`，被占体素向 3 圈邻域扩散 |
| 距离缩减 | `getDistance()`：ESDF 距离减去该值 | 减 0.3m → ESDF 距离自动扣除膨胀裕度 |

grid_map 膨胀逻辑完全不动，只改参数值。`INFLATE_RADIUS=0.3` 作为唯一事实来源，由 `config.sh` 统一下发到预计算和运行时两处。

---

## 九、全局 SFC 地图数据结构

### 9.1 文件格式 (`sfc.bin`)

```
header:
  - version: uint32
  - num_polyhedra: uint32
  - bbox_min: float64[3]
  - bbox_max: float64[3]
  - occ_resolution: float64          # 校验与 .occ 一致性

polyhedra[]:
  - num_planes: uint32
  - hPoly: float64[num_planes × 4]   # 半空间矩阵 (行主序)
  - center: float64[3]
  - bbox_min/max: float64[6]          # 多面体 AABB (加速空间查询 + 邻接预筛选)

spatial_index:
  - grid_dims: uint32[3]
  - grid_cell_size: float64
  - cells[]: uint32[]                 # 每个 cell → polyhedron_ids 列表

adjacency:
  - num_edges: uint32
  - edges[]: uint32[2] × num_edges    # [poly_id_a, poly_id_b]
```

### 9.2 邻接图构建（AABB 预筛选）

每个凸多面体预存其 **AABB（Axis-Aligned Bounding Box，轴对齐包围盒）**：`[xmin, xmax] × [ymin, ymax] × [zmin, zmax]`（已在 sfc.bin 的 `bbox_min/max` 字段中）。

两个 AABB **相交**当且仅当三个轴上都重叠：

```
xmin_i < xmax_j AND xmax_i > xmin_j  AND
ymin_i < ymax_j AND ymax_i > ymin_j  AND
zmin_i < zmax_j AND zmax_i > zmin_j
```

（6 次浮点比较，~1ns）

构建时对每对多面体使用 broad-phase / narrow-phase 模式：

```
对每对 (i, j):
  1. Broad-phase: AABB(i) 与 AABB(j) 是否相交？
     → 6 次浮点比较，~1ns
     → 不相交 → 跳过 (> 90% 对被剔除)
     → 相交   → Step 2
  2. Narrow-phase: geo_utils::overlap(hPoly[i], hPoly[j], 0.01)
     → 精确凸多面体相交测试，~0.1-0.5ms
     → 为真 → 添加边 (i, j)
```

效果：200 多面体，20,000 对中 > 90% 被 AABB 快速剔除，只剩 ~1000-2000 对需要精确 overlap 测试，总耗时 ~0.1-1s。

---

## 十、关键细节

### 10.1 多面体数量控制

室内场景（20m×20m×4m），2m 步长 → ~200 种子点 → ~200 个多面体（冗余裁剪后 ~150）。A\* 搜索 ~0.3ms。大场景（50m×50m）~1250 种子 → 裁剪后 ~800，A\* 搜索 ~1-2ms。

### 10.2 连续目标点的走廊热启动

连续任务中相邻目标点空间接近（orbit 圆弧路径点间距 < 2m），上个目标的走廊链末尾多面体大概率覆盖下个目标的起点。缓存上次的 `goal_poly_id`，新目标搜索时若 odom 在同一多面体，优先在局部邻域试探。

### 10.3 SFC 预计算性能

~200 种子点 × 4 次 FIRI 迭代 × MVIE L-BFGS 优化，每种子 ~5-10ms → 总计 **~1-2s**。邻接图构建 ~0.1-1s。预处理总计 ~2-3s。

### 10.4 体素地图与膨胀参数一致性

SFC 预计算使用 `3dgs_inflated.occ`（已预膨胀 `INFLATE_RADIUS`）。运行时 grid_map 的 `obstacles_inflation` 使用**相同值**（`INFLATE_RADIUS`），由 `config.sh` 统一下发。

- 预计算端：`config.sh` → `run_preprocess.sh` → 体素化脚本（`INFLATE_RADIUS` 作为膨胀参数） → `3dgs_inflated.occ` → `sfc_generate`（FIRI 在膨胀体素补集中生长）
- 运行时端：`config.sh` → `collect_group.sh` → `ego_planner.sh` → `roslaunch ... obstacles_inflation:=$INFLATE_RADIUS`
- `sfc.bin` header 记录 `occ_resolution`，加载时校验

### 10.5 编译依赖

从 gcopter 复制以下仅头文件的库，**仅用于预计算工具（`sfc_generate.cpp`）**，运行时不需要：

| 文件 | 用途 |
|------|------|
| `firi.hpp` | FIRI 凸多面体膨胀 |
| `voxel_map.hpp` | 体素地图（加载 `.occ` 用于 SFC 生成） |
| `voxel_dilater.hpp` | 体素膨胀宏 |
| `geo_utils.hpp` | 多面体相交测试 (overlap) |
| `sdlp.hpp` | 线性规划（FIRI MVIE 依赖） |
| `quickhull.hpp` | 快速凸包（geo_utils 依赖） |

运行时**不依赖** gcopter 的任何代码，只依赖 SfcMap（自研）和 grid_map（已有）。

**不引入**：`minco.hpp`、`flatness.hpp`、`gcopter.hpp`、`sfc_gen.hpp`、`trajectory.hpp`、`lbfgs.hpp`（ego-planner 已有自己的 L-BFGS）。

---

## 十一、分阶段实施计划

### 阶段 A：SFC 预计算工具（C++ CLI）

**文件**：`src/tools/sfc_generator/sfc_generate.cpp`

**流程**：
1. 加载 `3dgs_inflated.occ` → VoxelMap
2. 提取全部障碍物表面点 → KD-tree
3. 自由空间中 ~2m 步长种子点
4. 每种子点 FIRI 膨胀（`a = seed, b = seed + (0.01, 0, 0)`）
5. 冗余裁剪（带 articulation point 检查）
6. 覆盖率验证（随机采样 5000 点，> 95%）
7. 邻接图构建（AABB 预筛选 + overlap 精确检测）
8. 序列化 sfc.bin

### 阶段 B：SfcMap 模块

**文件**：
- `plan_env/include/plan_env/sfc_map.h`
- `plan_env/src/sfc_map.cpp`

**核心方法**：
- `loadFromFile(path)` — 加载 sfc.bin，构建空间索引 + 邻接表
- `locatePoint(pt)` → poly_id — 半空间成员查询
- `findCorridor(start_id, goal_id)` → corridor_ids — A\* (heuristic = 中心到目标欧氏距离)
- `getCorridorConstraints(corridor_ids)` → hPolys
- `isLoaded()` → bool

### 阶段 C：PolyTrajOptimizer 新增 SFC 代价项

**文件**：`traj_opt/src/poly_traj_optimizer.cpp`

**改动**：在 `costFunctionCallback` 中新增：
- `sfcGradCostP(i_dp, p, gradp, costp)` — 计算控制点到所属多面体边界的距离代价
- 权重 `w_sfc` 新增为优化参数（`optimization/weight_sfc`，默认 1000）

### 阶段 D：改造 planner_manager

**文件**：`plan_manage/src/planner_manager.cpp`

**改动**：
- `initPlanModules()` 中加载 SfcMap
- `reboundReplan()` 中：若 SFC 可用 → `locatePoint` + `findCorridor` → 将 hPolys 传入 PolyTrajOptimizer
- `checkCollision()` 保持不变（继续用 grid_map + 膨胀系数 = 0）
- SFC 不可用时回退原逻辑

### 阶段 E：FSM 适配

**文件**：`plan_manage/src/ego_replan_fsm.cpp`

**改动**：
- `GEN_NEW_TRAJ`：走 SFC 增强的 planner_manager
- `REPLAN_TRAJ`：重搜索 SFC 走廊 + 重优化
- 新增 `sfc/enabled`、`sfc/map_file` 参数读取
- grid_map 订阅和 raycast 保持运行

### 阶段 F：采集流程对接

- `ego_planner.sh`：自动发现 `$SCENE_DIR/output/sfc.bin`，存在则传 `sfc/enabled=true`
- `collect_sim.launch`：新增 `sfc/enabled`、`sfc/map_file` 参数；`obstacles_inflation` 改为 0
- `run_preprocess.sh`：体素化后插入 SFC 生成步骤

---

## 十三、采集程序与 ego-planner-sfc 的接口分析

### 13.1 调用链路

```
run_collect.sh
  → container_create.sh (启动 gs-collection 容器)
  → docker exec → collect_dataset.sh
      → collect_scene.sh $SCENE_DIR ...
          → targets_generator.sh → all_tasks.txt (目标点序列)
          → 循环每个任务组:
              → collect_group.sh
                  → ego_planner.sh $INIT_PARAMS       ← 启动规划器
                  → gspc_publisher.sh $SCENE_DIR       ← 点云发布
                  → gsplat_renderer.sh $SCENE_DIR       ← 渲染
                  → goal_sender.sh (--continuous 或逐目标) ← 发送目标
                  → data_saver.sh                        ← 数据落盘
```

### 13.2 关键接口逐层分析

**层 1：collect_group.sh → ego_planner.sh**

```
collect_group.sh:
  SCENE_DIR=$(head -n 1 "$SRC_DIR/temp/scene.txt")   # 场景目录
  INIT_PARAMS=$(sed -n "1p" "$SRC_DIR/temp/task.txt") # 初始位姿 "x y z"
  bash ego_planner.sh $INIT_PARAMS

ego_planner.sh:
  INIT_X=${1:-0.0}, INIT_Y=${2:-0.0}, INIT_Z=${3:-1.5}
  SCENE_DIR=$(head -n 1 "$SRC_DIR/temp/scene.txt")
  roslaunch ego_planner collect_sim.launch init_x:=$INIT_X init_y:=$INIT_Y init_z:=$INIT_Z
```

✅ **无改动**。`ego_planner.sh` 已经拿到了 `SCENE_DIR`，SFC 文件就在 `$SCENE_DIR/output/sfc.bin`。

**层 2：ego_planner.sh → collect_sim.launch**

当前传递的 arg：
```
init_x, init_y, init_z
```

需要新增：
```
sfc/enabled:  由 ego_planner.sh 自动检测 sfc.bin 是否存在
sfc/map_file: $SCENE_DIR/output/sfc.bin
```

改动：`ego_planner.sh` 加 3 行检测逻辑，`collect_sim.launch` 加 2 个 arg。

**层 3：ROS Topic 接口（完全不改）**

| Topic | 方向 | 类型 | 说明 |
|-------|------|------|------|
| `/uav_actions` → `/goal` | sub | PoseStamped | goal_sender 发布，FSM waypointCallback 消费 |
| `/drone_0_visual_slam/odom` → `~odom_world` | sub | Odometry | 仿真 odom，FSM odometryCallback 消费 |
| `/mid360/points` → `~grid_map/cloud` | sub | PointCloud2 | gspc_publisher 发布，grid_map 消费 |
| `/planning/pos_cmd` ← `/position_cmd` | pub | PositionCommand | FSM/traj_server 发布，so3_control 消费 |
| `/planning/yaw_cmd` | sub | Float64 | 外部 yaw 指令 |
| `/traj_done` | pub | Bool | FSM 发布，pub_goal.py 消费 |
| `/goal_abandoned` | pub | Bool | FSM 发布，pub_goal.py 消费 |
| `/goal_adjusted` | pub | PoseStamped | FSM 发布（目标被障碍物挡住时调整），pub_goal.py 消费 |

✅ **全都不改**。SFC 的引入对 topic 层完全透明——优化器内部新增代价项，输入输出不变。

**层 4：launch 参数变更**

| 参数 | 当前值 | 新值 | 说明 |
|------|--------|------|------|
| `grid_map/obstacles_inflation` | 0.1 | **0.3**（统一 `$INFLATE_RADIUS`） | 与预计算膨胀保持一致 |
| `sfc/enabled` | (无) | **自动检测** | sfc.bin 存在 → true |
| `sfc/map_file` | (无) | **`$SCENE_DIR/output/sfc.bin`** | SFC 地图路径 |
| `optimization/weight_sfc` | (无) | **1000** | SFC 代价权重 |

**层 5：规划器 FSM 的碰撞检测**

```
当前: checkCollision() → map->getOcc(pos) → getInflateOccupancy(pos)
                                            → occ_buf_inf_ (inf_grid=1, 膨胀 0.1m)
新:   checkCollision() → map->getOcc(pos) → getInflateOccupancy(pos)
                                            → occ_buf_inf_ (inf_grid=3, 膨胀 0.3m)
```

✅ **调用代码不动**，只改 launch 中的 `obstacles_inflation` 值。膨胀参数由 `config.sh` 的 `INFLATE_RADIUS` 统一控制。

**层 6：预处理链**

```
当前: 解压 → 去噪 → 体素化 → 建图
新:   解压 → 去噪 → 体素化 → 建图 → [SFC 生成]
```

SFC 生成读取 `3dgs_inflated.occ`，输出 `sfc.bin` 到场景目录。后续采集时 `ego_planner.sh` 自动发现。

### 13.3 总结：接口影响范围

| 层 | 改动量 | 说明 |
|----|--------|------|
| ROS Topics | **零** | 所有 topic 不变 |
| pub_goal.py / data_saver.py | **零** | 不感知规划器内部 |
| collect_group.sh / collect_scene.sh | **零** | 不感知 |
| ego_planner.sh | **10 行** | 检测 sfc.bin + 传参（SFC + inflation） |
| collect_sim.launch | **6 行** | 新参数 + inflation 用 arg 传入 |
| planner_manager.cpp | ~35 行 | SFC 走廊搜索逻辑 |
| poly_traj_optimizer.cpp | ~30 行 | SFC 代价函数 |
| ego_replan_fsm.cpp | ~10 行 | 参数读取 |
| run_preprocess.sh | **2 行** | SFC 生成步骤 |
| 新增文件 | **3 个** | sfc_generate.cpp + sfc_map.h/cpp |

---

## 十二、需要修改/新增的文件清单

### 新增文件

| 文件 | 用途 |
|------|------|
| `src/tools/sfc_generator/sfc_generate.cpp` | SFC 预计算工具 (C++ CLI) |
| `src/ros_ws/ego-planner-sfc/src/planner/ego_planner/plan_env/include/plan_env/sfc_map.h` | SfcMap 类声明 |
| `src/ros_ws/ego-planner-sfc/src/planner/ego_planner/plan_env/src/sfc_map.cpp` | SfcMap 实现 |

### 从 gcopter 引入（仅几何工具）

| 文件 | 用途 |
|------|------|
| `firi.hpp` | FIRI 凸多面体膨胀 |
| `voxel_map.hpp` | 体素地图（预计算工具加载 .occ） |
| `voxel_dilater.hpp` | 体素膨胀宏 |
| `geo_utils.hpp` | 多面体相交测试 |
| `sdlp.hpp` | 线性规划求解器 |
| `quickhull.hpp` | 快速凸包 |

### 需修改的已有文件

| 文件 | 改动 |
|------|------|
| `traj_opt/src/poly_traj_optimizer.cpp` | 新增 `sfcGradCostP` + `w_sfc` 权重 |
| `traj_opt/include/optimizer/poly_traj_optimizer.h` | 新增 SFC 代价方法声明 + 权重成员 |
| `plan_manage/src/planner_manager.cpp` | SFC 走廊搜索 + grid_map 碰撞检测 (膨胀系数=INFLATE_RADIUS) |
| `plan_manage/include/plan_manage/planner_manager.h` | 新增 SfcMap 成员、`use_sfc_` 标志 |
| `plan_manage/src/ego_replan_fsm.cpp` | 新增 SFC 参数读取 |
| `plan_manage/include/plan_manage/ego_replan_fsm.h` | 新增参数标志 |
| `plan_manage/launch/collect_sim.launch` | 新增 `sfc/*` 参数 |
| `traj_opt/CMakeLists.txt` | 添加引入的 header 路径 |
| `plan_env/CMakeLists.txt` | 添加 sfc_map.cpp 编译 |
| `src/scripts/utils/ego_planner.sh` | 新增 SFC 检测 + `obstacles_inflation` 参数传递 |
| `src/scripts/utils/collect_group.sh` | 传入 `$INFLATE_RADIUS` 给 `ego_planner.sh` |
| `src/scripts/run_preprocess.sh` | 预处理链加入 SFC 生成 |

### 不需要修改的文件

- `traj_server.cpp/h` — 不感知
- `raycast.cpp/h` — 完整保留
- `path_searching/` (A*) — 保留作回退
- `uav_simulator/` — 全部不变
- `traj_utils/plan_container.hpp` — 兼容
- `collect_scene.sh` / `collect_dataset.sh` — 无需改动
- `targets_generator/` — 逻辑不变（仅路径改为 `output/`）

---

## 十四、实现补充与修正（相对初版方案）

> 本节记录实际实现中相对初版方案的偏差、修正和新增功能。以本节为准。

### 14.1 膨胀系数：统一而非归零（修正 §8）

初版方案设 `obstacles_inflation=0`，实测会导致 SFC 走廊（+0.3m 裕度）与 grid_map（0m）边界不一致，两个代价项互斥。**修正为统一膨胀半径**：

```
config.sh: INFLATE_RADIUS=0.3, OCC_RESOLUTION=0.1
  ├── 预处理端 → 3dgs_inflated.occ (体素膨胀 0.3m) → sfc.bin
  └── 运行时端 → collect_group.sh → ego_planner.sh → collect_sim.launch
                → grid_map: obstacles_inflation=0.3, resolution=0.1
```

三处边界对齐（真实障碍物表面 +0.3m）：SFC 多面体、grid_map ESDF、checkCollision。

- `grid_map.cpp`：`resolution` 参数由注释改为激活，未显式设置时回退旧公式 `max(inflation/3, 0.1)`
- 参数链：`config.sh` → `collect_group.sh` → `ego_planner.sh`(arg 4/5) → `collect_sim.launch`(arg) → grid_map param

### 14.2 目录结构：`output/` 集中产物

预处理与运行时产物统一放到 `{scene}/output/`，与 InteriorGS 原生文件（`3dgs_compressed.ply`、`labels.json` 等）隔离：

```
{scene}/
  ├── 3dgs_compressed.ply, labels.json, ...   ← InteriorGS 原生（不动）
  └── output/                                  ← 全部预处理产物
      ├── 3dgs.ply, 3dgs_denoised.ply
      ├── 3dgs.voxel.{json,bin}
      ├── 3dgs.occ, 3dgs_inflated.occ
      └── sfc.bin                              ← SFC 文件（原 scene_sfc.bin 更名）
```

`--clean` 直接删 `output/` 整个目录。相关路径更新：`preprocess.sh`、`ego_planner.sh`、`gspc_publisher.sh`、`gsplat_renderer.sh`、`targets_generator/utils.py`。

### 14.3 SFC 生成 bug 修复（sfc_generate.cpp）

初版实现有**两处** AABB 相关 bug，连锁导致 SFC 失效 / 初始化卡死。

**Bug 1：反向 AABB（多面体被裁光）**

1. `computePolyAABB` 用"单半平面投影"算 AABB → 斜平面产出 min>max 的反向盒子
2. → `aabbOverlap` 恒 false → 邻接图零边 → `pruneRedundant` 误删至只剩 2 个多面体
3. → 覆盖率 8%，可视化空点云

修复：
- `computePolyAABB` 改用 `geo_utils::enumerateVs` 枚举顶点算真实 AABB
- 禁用 `pruneRedundant`（SFC 走廊需要冗余重叠，室内 ~50 个多面体无需裁剪）

**Bug 2：退化无界 AABB（初始化卡死）**

- `geo_utils::enumerateVs` 偶尔对未完全闭合的 FIRI 多面体返回天文数字顶点坐标（如 1.4×10³³ m）
- → AABB 无界 → `publishAllPolyhedra` 采样循环 `for(x=bb_min; x<=bb_max; x+=0.3)` 要跑 ~10³³ 次 → ego-planner 初始化永久卡死

修复：`computePolyAABB` 增加场景边界校验（留 1m 余量）+ `std::isfinite` 拦截 NaN/Inf，退化多面体直接丢弃。

**结果**：48 个有效多面体（丢弃 3 个退化），覆盖率 92.2%，邻接图 498 条边，最大单轴尺寸 14.8m（场景内）。

### 14.4 SFC 可视化

> SFC = **Safe Flight Corridor**（安全飞行走廊）。

`SfcMap::buildPolytopeMarkers`（移植自 GCOPTER `visualizer.hpp:visualizePolytope`）将半空间矩阵三角化，填入 `Marker`：

| 话题 | Marker 类型 | 颜色 | 内容 | 时机 |
|------|------------|------|------|------|
| `/sfc/mesh` | `TRIANGLE_LIST` | 绿色 α=0.15 | 当前走廊半透明面片 | 每次重规划 |
| `/sfc/edge` | `LINE_LIST` | 绿色 α=0.90, width=0.04 | 当前走廊棱边 | 每次重规划 |

生成流程：`hPoly → enumerateVs 顶点枚举 → quickhull 三角化 → 累积三角形到 mesh → 从三角形取边到 edge`。无 `lifetime`（persistent），每次 publish 自动替换上一条走廊，持续显示直到下次规划覆盖。

> §14.4 原始版本基于 `PointCloud2` 采样点云可视化（已废弃），替换为 GCOPTER 风格 mesh+edge。

### 14.5 最终目标点发布

FSM 在 `planNextWaypoint`（所有目标设定的统一入口）发布最终目标点：

- 话题：`/planning/goal`，类型 `geometry_msgs::PoseStamped`

### 14.6 grid_map 可视化优化

- `visual_inflat_map_height` 原仅作用于膨胀图 `publishMapInflate()`，现同时应用于非膨胀图 `publishMap()`，两图层高度过滤一致
- 删除 `ros_utils/data_collection/pub_occ_map.py` 与 `occ_map_publisher.sh`：`3dgs.occ` 的 RViz 可视化改由 ego-planner 自身建图话题承担

### 14.7 gspc_publisher 点云选择

`gspc_publisher.sh` 由 `collect_group.sh` 传入 PLY 路径（默认 `output/3dgs_denoised.ply` 去噪版），C++ 节点保持单 PLY 输入不变，只发布一种全局点云 + LiDAR。

### 14.8 RViz 配置（default.rviz）

新增显示项：
- Mapping 组：`sfc_mesh`（`/sfc/mesh`，在线走廊面片）、`sfc_edge`（`/sfc/edge`，在线走廊棱边）
- Planning 组：`goal_point`（Marker，话题 `/ego_planner_node/goal_point`）

### 14.9 构建系统

`run_build.sh all` 编译三部分：`sfc_generate`（宿主机 cmake CLI）+ `ego-planner-sfc` + `ros_utils`（容器内 catkin）。`sfc_generate` 输出到 `src/tools/sfc_generator/bin/`，`--clean` 一并清理。

---

## 十五、在线点对点 SFC 改造（文件级方案 + 进度）

> 把当前"全局预生成 48 块多面体 + 序数比例映射"的**静态 SFC**，改造为
> **"存全局膨胀占据图 + 每次重规划沿 A* 折线实时生成走廊 + 按 piece 绑定约束"**。
> 本章既是文件级改动清单，也标注实现进度（✅ 已完成 / ⬜ 待做）。

### 15.1 核心思路与病根对照

| 病根（§十四 静态方案） | 新方案对策 |
|------|------|
| 静态图质心距离 A* 找走廊，可能折返 | start→goal 的 A* 折线直接膨胀，天然顺 |
| 序数比例映射 `poly_idx=(i_dp*K)/N`（几何错位）❌ | **piece↔多面体绑定**（第 i 段轨迹落在第 i 个多面体）✅ |
| 单点 FIRI，多面体畸形 | 路径段 `a→b` FIRI，规整 |
| 全局静态图 vs 在线局部图双图冲突 | 单一全局膨胀图，A* 与 SFC 同源 |
| 全场 48 块可视化糊一起 | 只画当前走廊十几块（§14 已用 mesh+edge 解决） |

**关键复用（不重造轮子）**：
- `convexCover` / `shortCut`：移植自 GCOPTER `sfc_gen.hpp`，只依赖 `firi.hpp`+`geo_utils.hpp`（本仓库 `traj_opt/include/optimizer/gcopter_geo/` 已有）。**丢弃其 `planPath`（OMPL RRT*）**。
- 全局图：复用 `gcopter_geo/voxel_map.hpp`（`getSurf`/`getSurfInBox`/`query`/`posD2I`/`posI2D`）。
- occ 加载：复用 `tools/sfc_generator/sfc_generate.cpp` 的 `loadOccFile`（44B header + uint8 C-order）。

### 15.2 数据流总览（新）

**预处理阶段**（离线，一次）：`3dgs_inflated.occ` 就地保留，**不再生成 `sfc.bin`**。

**采集阶段**（在线，每次重规划）：
```
ego_planner 启动
  └─ 读 3dgs_inflated.occ ─▶ 常驻全局 VoxelMap + surf 障碍表面点
reboundReplan(start, goal):
  1. frontendAStar: start→goal 折线（全局膨胀图，26 邻域 A*，窗口限制）
  2. simplifyPath: line-of-sight 抽稀
  3. 逐段取局部 surf 点（getSurfInBox 查段包围盒邻域）
  4. convexCover: 逐段 FIRI 膨胀 → hPolys（有序，piece 对齐）
  5. shortCut: 删冗余多面体
  6. 优化器: setSfcCorridor(hPolys) + piece 绑定约束
  7. 可视化: publishCorridor(mesh+edge)
```

### 15.3 文件级改动清单

**✅ A. 新建 `GlobalSfcMap` 类（在线 SFC 生成器）— 已实现**

新增文件：
- `plan_env/include/plan_env/global_sfc_map.h`
- `plan_env/src/global_sfc_map.cpp`（已加入 `plan_env/CMakeLists.txt`，容器内编译通过）

已实现职责：
- `loadOccMap(occ_path)`：`.occ` → `voxel_map::VoxelMap`，`dilate(0)` 提 surf 障碍表面。
- `frontendAStar(start,goal,path)`：全局膨胀图上的 3D 栅格 A*（26 邻域 + 欧氏启发），搜索窗口限制在 `[start,goal]` 包围盒 ± `astar_search_margin`（默认 2.0m），稀疏哈希 open/close，`nudgeToFree` 容错（端点落障碍内则外扩到最近自由体素），端点用真实 start/goal 替换体素中心。
- `generateCorridor(path,hPolys)`：`simplifyPath`（line-of-sight 抽稀）→ 逐段 `getSurfInBox` 取局部 surf → `convexCover` 逐段 FIRI（移植自 `sfc_gen.hpp`，去 OMPL）→ `shortCut` 删冗余。
- `publishCorridor(...)`：复用 `SfcMap::buildPolytopeMarkers`（GCOPTER 风格 mesh+edge）。
- 参数注入 `setParams(search_margin, simplify_eps, corridor_range, corridor_progress)`。

> 设计选择：新建 `GlobalSfcMap` 而非改 `SfcMap`，语义完全不同（在线生成 vs 静态查表）。`SfcMap::buildPolytopeMarkers` 作为公共可视化 util 保留复用。

**✅ B. 删除/废弃旧静态 SFC**
- 删除 `src/tools/sfc_generator/`（整个 CLI 工具）。
- 废弃 `plan_env/sfc_map.h/cpp` 中：`loadFromFile`/`locatePoint`/`getNearestPolyId`/`findCorridor`/`getCorridorConstraints`/`SfcPolyhedron`/邻接图/空间索引/反序列化。保留 `buildPolytopeMarkers`。

**✅ C. `plan_manage/planner_manager` 接线**
- `initPlanModules`：参数 `sfc/map_file`(.bin) → `sfc/occ_file`(.occ)；`sfc_map_.reset(new GlobalSfcMap); loadOccMap(occ_file)`；删除 `publishAllPolyhedra`；保留 4 个走廊可视化 publisher。
- `reboundReplan`（当前 128-152 行整段重写）：
  ```
  if (isSfcReady()) {
    std::vector<Eigen::Vector3d> path;
    if (sfc_map_->frontendAStar(start_pt, final_goal, path)) {
      std::vector<Eigen::MatrixX4d> hPolys;
      if (sfc_map_->generateCorridor(path, hPolys)) {
        poly_traj_opt_->setSfcCorridor(hPolys);   // 有序
        poly_traj_opt_->setUseSfc(true);
        sfc_map_->publishCorridor(...);
      } else setUseSfc(false);                     // 回退纯 ESDF
    } else setUseSfc(false);
  }
  ```

**✅ D. 前端 A* 选型 —（决策确定 + 已实现）**
- **A* 而非 RRT\***：确定性、有界耗时；RRT\* 随机性在高频重规划下是负资产（同一场景每帧走廊抖动）。
- **路线 D1（已采纳）**：`GlobalSfcMap` 内自带轻量 3D A*，直接查 `VoxelMap::query`，**不复用 `dyn_a_star`**（它与在线 `MapManager` 耦合深，解耦成本 > 重写）。

**✅ E. 优化器：序数映射 → piece 绑定**（`traj_opt/src/poly_traj_optimizer.cpp`）
- 关键发现：`addPVAJGradCost2CT` 外层循环变量 `i` **就是轨迹 piece 索引**，内层 `j` 是 piece 内采样点。
- 改法：调用处（2278、2687 行）`sfcGradCostP(i_dp,...)` → `sfcGradCostP(i,...)`；函数体按 piece 取多面体 `poly_idx = min(piece_idx, K-1)`（推荐弧长比例 `floor(piece_arc_ratio*K)`，比序号映射准）。
- 删除 `sfcGradCostP` 开头 `i_dp > two_thirds_id → return false`（走廊约束应覆盖全轨迹）。
- ⚠️ **本方案最需验证的一环**：piece↔poly 对齐。先打印 `piece_num` vs `hPolys.size()` 确认映射合理再调权重。

**✅ F. 参数与脚本链**
- `collect_sim.launch`：`sfc_map_file`(.bin) → `sfc_occ_file`(.occ)；新增 `sfc/astar_search_margin`(2.0)、`sfc/path_simplify_eps`(0.2)、`sfc/corridor_range`(3.0)、`sfc/corridor_progress`(3.0)；`weight_sfc` piece 绑定后重调。
- `ego_planner.sh`：检测 `output/3dgs_inflated.occ` 而非 `output/sfc.bin`。
- `preprocess.sh`：删除 SFC 生成阶段（Stage 5）。
- `build.sh` / `run_build.sh`：删除 `build_sfc_generate` 及 `tools/sfc_generator` 清理逻辑。

**✅ G. CMakeLists — 已完成**
- `plan_env/CMakeLists.txt` `add_library` 已加入 `src/global_sfc_map.cpp`；`../traj_opt/include` 已在包含路径中，`firi/geo_utils/voxel_map` 头文件可直接 include。

### 15.4 各步骤实时性预算

| 步骤 | 典型 | 最坏 | 优化手段 |
|------|------|------|------|
| A* 前端（D1，限窗口） | 3~8ms | 30ms | 包围盒限制搜索范围 |
| 路径抽稀 | <1ms | 1ms | line-of-sight 跳点 |
| 裁局部点（getSurfInBox） | 2~5ms | 5ms | **必做**，否则遍历全场 25ms |
| convexCover | 8~18ms | 30ms | 抽稀减段数 |
| shortCut | 2~5ms | 8ms | — |
| **SFC 净新增小计** | **15~35ms** | **~75ms** | — |
| 后端优化（本就有） | 20~50ms | 80ms | — |

**典型室内单次规划 35~85ms，满足 10Hz 重规划。** 最坏场景（大厅+密集家具）可能触 100ms+，届时降频到 5~8Hz。

### 15.5 实施顺序与进度

1. ✅ **新建 `GlobalSfcMap`**：`loadOccMap` + 内置 A*（D1）+ `convexCover`/`shortCut` 移植 + `getSurfInBox` 局部点 + 可视化。容器内 `catkin build` 全栈通过（13 包，0 失败）。
2. ✅ **接线 planner_manager**：替换 `reboundReplan` SFC 段，先只可视化走廊（不接优化器），RViz 看走廊是否沿路径、规整。
3. ✅ **优化器 piece 绑定**：改 `sfcGradCostP`，打印 `piece_num` vs `hPolys.size()`，调 `weight_sfc`。
4. ✅ **清理**：删 `sfc_generator`、`preprocess.sh` Stage 5、`build.sh` 相关、旧 `sfc_map` 废弃函数。
5. ✅ **参数与脚本链**：launch / ego_planner.sh。
6. ⬜ **端到端采集验证**：对比"纯局部 ESDF" vs "在线 SFC"轨迹质量。

### 15.6 风险点

- **piece↔poly 对齐**（§15.3 E）：最大不确定性，映射策略需实测。
- **A* 全局图性能**（§15.3 D）：大场景靠搜索窗口 + `kMaxExpand` 上限兜底。
- **膨胀一致性**：A* 查询、FIRI 障碍点、优化器 ESDF 三者同源 `3dgs_inflated.occ`（+0.3m），无冲突。
- **回退健壮性**：A* 失败 / 走廊空 / 段数为 0 时干净回退纯 ESDF（`setUseSfc(false)`），不崩。
