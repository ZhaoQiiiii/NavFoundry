# ego-planner-sfc 问题清单与改造方案

> 2026-07-16 生成，2026-07-17 复核定稿。基于 plan_env / traj_opt / path_searching / plan_manage 全量源码精读。
> ★ = 已逐行核实源码；无 ★ 条目动手前先复核行号（行号基于分支 ego-planner-sfc, HEAD c95709a，修改后会漂移）。
> 执行顺序一律以 [§五 改造实施方案](#五改造实施方案按步执行) 为准。

---

## 一、架构决策（已定，全文前提）

1. **静态避障 = 全局 SFC**（`.occ` 已编码全部障碍），**动态避障/兜底 = 局部 grid_map**（checkCollision → 触发重规划重建走廊）。走廊**不**融合在线感知。
2. **SFC 升级为轨迹优化硬约束**：gcopter `forwardP` 式变量消除——中间 waypoint 限制在相邻多面体交集内；连续采样点保留积分软罚。软约束 `sfcGradCostP` 路径保留为回退分支，不删除。
3. **运行时 sml_/big_ 地图纯 LiDAR 在线构建，不读预处理文件**；离线↔在线的对齐方向是"`.occ` 文件迁就运行时网格约定"。ESDF 理想形态："硬约束定可行域（表面+0.3m），ESDF 做域内软推离"——推离由 `obstacle_clearance_soft` 控制（⚠️ 当前零权重空转，须先启用，见 P33；`obstacle_clearance` 是 {p,v} 锚点代价的参数，勿混淆）。

---

## 二、地图一致性分析（硬约束的前提）

### 2.1 结论

三层边界只需**有序**，不必相等：`ESDF 零边界 ≤ SFC 硬约束边界(表面+0.3m) = checkCollision 边界(表面+0.3m)`。

"SFC ⊆ grid_map 自由区"按构造**近似成立**：同源（`3dgs_denoised.ply` 同时供体素化与 gspc LiDAR 模拟）、两侧膨胀同为 Chebyshev 立方 3 格 @0.1m（`voxel_octree.py:143` dilate_occ ↔ grid_map changeInfBuf；分辨率一致仅对 sml_ 成立）。机理链：

```
grid_map 占据 ⊆ dilate³(LiDAR 命中) ⊆ dilate³(.occ 占据) ⟹ SFC ⊆ grid_map(自由 ∪ 未知)
                      ↑ 漏洞环节：P37 质心偏移（≤1 格）
```

### 2.2 松弛带账本（sml_ ↔ SFC，总计 ~0.25m → 目标 ~0）

| 来源 | 量 | 消除手段 | 步骤 |
|---|---|---|---|
| P35 栅格错位 | ≤0.1m | `.occ` origin 对齐 0.1 整数倍 | 第 3 步 |
| P37 质心偏移 | ≤0.1m | 降采样改"每 leaf 选原始点" | 第 3 步 |
| P34 FIRI 半体素 | 0.05m | surf 点向自由侧偏移半体素 | 第 3 步 |
| big_ ESDF 量化 | ±0.125m | 启用软推离后由 clearance 斜坡吸收 | 第 4 步 |
| 残余（体素化阈值/瞬态噪声） | 实测定 | 确有误报再加走廊内缩 δ≤0.05 | 第 2 步裁决 |

### 2.3 关键事实（★ 已核，勿再误判）

- **ESDF 距离源 = raw 占据格**：`isocc(id) = occ_buf_inf_[id] ≥ OBS_FLAG(10000)`（grid_map.h:59），膨胀圈 +1 计数不参与；`getDistance/getDistancePessi` 减一次 `obstacles_inflation_` = "相对名义边界(表面+0.3)的有符号余量"，语义正确。
- **ESDF 软推离当前空转**：`ESDFGradCostP`（poly_traj_optimizer.cpp:2810-2837）消费 `obstacle_clearance_soft`(launch=1.5) × `weight_obstacle_soft`(launch=**0.0**)；且只作用前 2/3 约束点（:2815）。优化器实际生效的避障 = {p,v} 锚点代价（obstacleGradCostP, wei_obs=10000, obstacle_clearance=0.1）。
- **big_ 硬编码** `paramAdjust(0.25, 20, 20, 5, ...)`（grid_map.cpp:1774）：launch 传入的 resolution 被覆盖；二值膨胀 = 2 格 = 0.5m，但采集参数（max_vel=1 → horizon 恒 6m → 永远 SLOW）下二值查询全走 sml_，**big_ 唯一消费点是优化器 ESDF**。
- **launch 参数作用域**：`occ_resolution` 只作用 sml_（且须与预处理 `.occ` 分辨率一致，SFC 读 `.occ` 文件头不看它）；`obstacles_inflation` 米值两图共用，但换算格数后 sml_=0.3m、big_ 二值=0.5m。

### 2.4 一致性问题项

**P33 ★ big_ 图**：残留两点——① 0.25m 网格量化噪声 ±0.125m，贴走廊边界最坏报 −0.125（~0.1m 级小对抗带）；② 二值膨胀 0.5m 零消费（算力浪费 + FAST 模式暗坑）。**修法**：启用软推离——`weight_obstacle_soft` 0→正值（10~100 起步实验）+ `obstacle_clearance_soft` 1.5→0.5~0.8m（1.5m 室内几乎处处触发会全域对抗）；可选 big_ 0.25→0.15m（算力 ×4.6）；二值图加 FAST 暗坑注释。硬约束落地、rebound 退役后锚点代价触发骤减，**启用软推离是必做**。

**P34 FIRI 半体素侵入（0.05m）**：surf 点 = 体素中心（global_sfc_map.cpp, `posI2D`），FIRI 切平面压在中心上 → 多面体可侵入占据体素半格。**修法**：surf 点向自由侧偏移半体素（不缩走廊）。

**P35 栅格错位（≤0.1m）**：grid_map 锚定世界原点（`pos2GlobalIdx = floor(pos/res)`），`.occ` origin 来自 bbox 变换（voxel_octree.py:138）非 0.1 整数倍。**修法**：预处理端 origin 对齐（一行），重跑预处理；⚠️ `.occ` 亦被 targets_generator / gcopter 共读，需同步确认下游。

**P36 体素化丢点（缩窄为抽查）**：已静态确认同源 ✓、`--surface` 只是不 fill 不丢点 ✓；剩余不确定性 = splat-transform 内部密度阈值 + log-odds 瞬态 + fading_time=5s 假障碍滞留。**验证**：飞行累积 LiDAR 点云逐点 ⊆ `3dgs.occ` 占据（±1 格容差）。

**P37 ★ 降采样质心偏移（≤0.1m）**：gspc 两级 `pcl::VoxelGrid`（gspc_publisher_node.cpp:38-57 加载端、:377-381 LiDAR 端，leaf=0.10）输出**质心而非原始点**，质心可落入不含任何 splat 的相邻 `.occ` 体素。**修法**：改"每 leaf 取最接近质心的原始点"（两处）。

---

## 三、问题清单（按主题分组，P 编号沿用）

### 3.1 SFC 走廊与优化链路

| # | 位置 | 问题 → 修法 |
|---|---|---|
| P1 ★ | planner_manager.cpp:131-148；poly_traj_optimizer.cpp:2278, 2772-2808 | **走廊索引映射错误（当前分支核心缺陷）**：走廊覆盖 start→final_goal 全程，局部轨迹只有 horizon（6m），进度比例映射把轨迹中后段罚向终点多面体——方向错误，与 {p,v} 锚点代价（10000 vs 1000）对抗；衔接区只按单多面体误罚；shortCut/FIRI 失败段 `continue`（global_sfc_map.cpp:394）加剧错位。→ 过渡版：走廊裁剪到 horizon 前缀（第 5 步）；完整修复并入硬约束（第 6–7 步，被 forwardP 整体取代） |
| P4 | global_sfc_map.cpp:23-88；优化器 fine check | 优化成功后无任何走廊成员校验，SFC 罚项失效无从发现 → 收敛后并集语义校验，先只打日志（第 5 步） |
| P6 | global_sfc_map.cpp:152-156 | A* 搜索窗口 = 起终点 AABB±2m，U 型障碍误报无路——恰好丢掉引入 SFC 要解决的场景 → 2m→5m→全图逐级放大（40 万节点上限兜底） |
| P8 | global_sfc_map.cpp:267-268 | A* 后端点回写无条件用原始点，把 nudgeToFree 挪出障碍的端点放回障碍 → 回写用 nudge 后坐标 + goal 回传规划侧（复用 `mondifyInCollisionFinalGoal`） |
| P9 ★ | poly_traj_optimizer.cpp:3265 | `wei_sfc_` 缺省 -1.0，未设参数的 launch 开 SFC 会**奖励**出走廊 → 缺省正值 + `setUseSfc(true)` 校验 >0 |
| P20 | global_sfc_map.cpp:277-289 | `lineOfSight` 0.5 体素点采样（跳端点）非精确体素遍历，细障碍可能漏检 → 顺手改精确遍历 |
| P27 | collect_sim.launch:17-18 | 默认 `sfc_enabled=false`——**按设计工作**（ego_planner.sh 自动检测 `.occ` 传参启用），勿当 bug 修；仅绕过脚本直接 roslaunch 时不生效 |

### 3.2 安全语义

| # | 位置 | 问题 → 修法 |
|---|---|---|
| P3 ★ | grid_map.h:644-660；dyn_a_star.h:75；fsm:883-888；map_interface.hpp:228（互相矛盾） | unknown/图外按自由空间，轨迹穿未知区不触发危险重规划，仅靠 ent_uk 限速（≥20/27 邻居未知才触发）兜底 → ⚠️ 勿一刀切按占据（LiDAR 4m < horizon 6m，会瘫痪规划器；原版 unknown=free 是有意的乐观探索）。正确修法 = **分域规则**（第 9 步）：走廊内 unknown 放行（SFC 已保证静态无障碍）、走廊外/无走廊（回退分支）保守。硬约束只管优化器输出，管不了回退模式、CRASH_RECOVER 逃逸、跟踪漂移、final_goal 检查——这些"走廊外"查询是分域规则存在的原因 |
| P5 ★ | ego_replan_fsm.cpp:928-933 | 紧急窗口内重规划失败且机体在（膨胀）障碍内 → 打印后**继续执行已知碰撞轨迹** → 转 CRASH_RECOVER（已有逃逸逻辑） |
| P31 | grid_map.h:644 系列 | 图外查询返回 FREE，与 P3 同根源 → 并入第 9 步分域一起处理 |
| P16 | grid_map.cpp:1201-1204 | 行人清除 demo 遗留：`setTarget` 强制抹除目标附近真实障碍——采集目标点常贴障碍，⚠️ 风险被低估 → 第 2 步实验时顺带观测，确有危害升级独立修复 |

### 3.3 执行与线程

| # | 位置 | 问题 → 修法 |
|---|---|---|
| P2 ★ | ego_replan_fsm.cpp:695 | final trials 循环 `if (ret) break;` 而 `SUCCESS=0` → **失败退出、成功重复**，重试机制失效 → 改 `if (ret == PLAN_RET::SUCCESS) break;` |
| P7 | fsm:114-124；traj_server.cpp:90-101 | 规划与喂狗同线程串行，replan 超 0.5s → traj_server 判心跳丢失，发一次悬停后**停发一切指令**，FSM 不知情 → ⚠️ 勿用独立线程喂狗（废看门狗）。定稿：① 超时后**持续**发悬停；② FSM 经成员对象加 `isCmdHalted()` 感知，恢复时起始状态从 odom 取；③ 耗时监控 >0.3s WARN，异步化仅在监控触发后做 |
| P10 | grid_map.cpp:575/628/675/723、:344/:477/:504、:481-486、:1317-1322 | 每帧 detach 线程 + 非 atomic 防重入标志 + while(true) 无退出 + 锁划分混乱 → 低配 CPU 线程堆积（已知"轨迹中断"另一半原因）→ 单工作线程+队列、atomic、统一锁 |
| P12 | poly_traj_optimizer.cpp:3275；dyn_a_star.h:118-123 | A* 节点池 100³ 硬编码——**原生 EGO 遗留，与 SFC 无关**（SFC 前端 A* 独立实现无池），只服务 rebound 碰撞段，走廊生效后触发更少 → `min(所需,上限)` + 既有段合并回退；⚠️ 勿按 horizon 动态扩池（30m@0.1 → 2700 万节点 GB 级） |

### 3.4 低危遗留（顺手修，动手前复核行号）

| # | 位置 | 问题 |
|---|---|---|
| P11 | poly_traj_optimizer.cpp:143-145, :3126 | 动力学复查被硬关（注释称 "seems useless"，可能作者有意，勿盲目恢复）；`start_jerk_.normalized()*max_jer_` 缺赋值 |
| P13 | dyn_a_star.h:14 | `1 >> 20` = 0（应为 `1 << 20`，祖传 bug，被 rounds 机制掩盖） |
| P14 | grid_map.cpp:993, 1133, 1494 | 数值梯度 27 样本除以 25.0，幅值系统性偏大 |
| P15 | ~~已撤回~~ | 见 §四 |
| P17 | grid_map.cpp:1023-1036 | 深度图指针先步进后判 0，检查的是下一像素（指针算术类结论，修前必单独复核） |
| P18 | grid_map.cpp:745-746 | fillESDF 用 C 风格 VLA，栈溢出风险 |
| P19 | grid_map.cpp:1768-1778 | sml_/big_ 对同一点云流双份 raycast+膨胀（双倍算力）；初始化窗口发同名 topic |
| P21 | ego_replan_fsm.cpp:190-221 | `uk_see_alot` 命名与行为相反；触发时每 tick 重规划+刷 ROS_ERROR 无限流 |
| P22 | ego_replan_fsm.cpp:160-162 | GEN_NEW_TRAJ 失败自旋，每 tick 最多 10 次完整规划无退避 |
| P23 | ego_replan_fsm.cpp:47 | `no_replan_thresh_` 硬编码 0.5m，launch 不可配 |
| P24 | fsm:354-360 vs traj_server.cpp:200-202 | 双重 yaw_reach 标准不一致（<10° vs <0.01rad），yaw 静差大时 WAIT_TARGET 卡死 |
| P25 | planner_manager.cpp:1133-1145 | EmergencyStop 轨迹首速度为零，非零速度急停 = 位置阶跃锁定，全靠底层控制器容忍 |
| P26 | collect_sim.launch:51, :58 | `grid_map/resolution` 声明两次（:51 被 :58 覆盖） |
| P28 | 未提交 diff | `fading_time 2→5`：更保守但假障碍滞留更久 |
| P29 | 多处 | 死代码/死参数：oc_a_star 整文件注释、gcopter.hpp 无人 include、`cpsDistGradCostP` 缺类限定（:2867）、`obs_clearance4_`/`min_ray_length_`/`brightness_threshold_`/`path_simplify_eps_` 读入未用（个别子项可能误报，修前确认）等 |
| P30 | poly_traj_optimizer.cpp 多处 | 硬编码密集：TRUST_REGION=0.6(:2714)、earlyExit 50ms(:463)、A* 0.1s、VZ=3/−2(:3024)、DACC=3.0/SIDE_ACC=1.5(:1653)、UNKNOWN_THRES=20(:1745)、STOP_GRID=0 禁用 tryExtendAndChkP(:1557) |
| P32 | 各 launch | `obstacles_inflation` 不一致（0.1/0.2/0.3）；`paramAdjust` 硬钳 inf_grid≤4 会静默改分辨率（grid_map.cpp:199-205） |

---

## 四、已撤回结论与废弃方案（防走回头路）

| 项 | 结论/方案 | 废弃原因 |
|---|---|---|
| P15 | "ESDF 双重减膨胀" | 距离源实为 raw 格（isocc≥10000），单次减法语义正确（2026-07-17 核实） |
| P33 旧版 | "优化器 ESDF 有效膨胀 0.5m / 门洞被 ESDF 封死" | 同上——0.5m 只存在于零消费的二值图 |
| 调 `obs_clearance` 0.1→0.2 | H3 初版方案 | 调错参数：它属 {p,v} 锚点代价；ESDF 推离由 soft 系参数控制且当前零权重空转 |
| big_ `inf_grid` 改 1 格 | H3 更早版 | 针对不存在的 ESDF 过膨胀 |
| 走廊整体内缩 δ=0.15~0.2 | H2 初版 | 封窄通道：0.9m 门洞膨胀后自由带仅 0.3m，两侧再缩 0.15 → 零宽 → 硬约束恰在瓶颈失效。改为源头分解（P34/P35/P37），残余 δ≤0.05 且仅实测有误报才加 |
| 离线静态 ESDF 预计算 | gap 抹平方案 C | 违背"运行时地图纯 LiDAR 在线构建"决策，且 P33 修正后必要性消失 |
| unknown 一刀切按占据 | P3 初版修法 | LiDAR 4m < horizon 6m，会瘫痪规划器 |
| 心跳改独立线程 | P7 初版选项 | FSM 卡死照样喂狗，看门狗名存实亡 |
| A* 池按 horizon 动态扩 | P12 初版修法 | 300³ ≈ 2700 万节点，GB 级内存 |
| 走廊 A* 只到 local target | H1 初版表述 | local target 选取本身依赖全局路径，会丢 U 型全局性；正确做法 = A* 仍到 final_goal，取 horizon 前缀 |

---

## 五、改造实施方案（按步执行）

> 每步含验证标准，验证通过再进下一步。改 cpp 后需 `run_build.sh` 重编；改预处理后需重跑 `run_preprocess.sh`。

### 第 1 步：一行级修复（半天，零风险扫清）
- **做**：P2（`ret == SUCCESS`）、P9（wei_sfc 缺省+校验）、P5（in-obs 转 CRASH_RECOVER）、P26（删重复声明）。
- **验证**：P2 构造首规划失败场景确认重试生效；P9 不设参数启动确认拒绝启用；P5 人为置入膨胀区触发；P26 用 `rosparam get` 确认生效值（roslaunch 对重复参数不告警，"无告警"验证不了）。

### 第 2 步：H6 飞行抽查（一次飞行 + 分析脚本）
- **做**：采集一次飞行的累积 LiDAR 点云，写小脚本逐点检查 ⊆ `3dgs.occ` 占据（±1 格容差）；统计走廊边界带 checkCollision 误报率；顺带观测 P16（setTarget 抹障碍）实际影响。
- **验证/裁决**：越界点在容差内 → splat-transform 无丢点阈值（P36 关闭）；误报率决定第 9 步是否需要残余 δ≤0.05；P16 是否升级。
- 静态部分已核毕（同源 ✓、--surface 不丢点 ✓、clearance 归属 ✓、发现 P37）。

### 第 3 步：源头对齐三件套（消除 ~0.25m 松弛带）
- **做**：P35（`voxel_octree.py` origin 对齐 0.1 整数倍 → 重跑预处理）→ P37（gspc 两级降采样改"每 leaf 选原始点"）→ P34（FIRI surf 点向自由侧偏移半体素）。
- **验证**：P35 新旧 `.occ` diff 仅边界一格，targets_generator/gcopter 下游坐标一致；P37 抽样确认输出点均在原始点所在 `.occ` 体素；P34 走廊 RViz 可视化无穿障。

### 第 4 步：启用 ESDF 软推离（P33/H3，纯参数）
- **做**：`weight_obstacle_soft` 0→正值（10~100 起步实验）、`obstacle_clearance_soft` 1.5→0.5~0.8m；big_ 二值膨胀图加 FAST 暗坑注释。
- **验证**：宽敞处轨迹离障距离增大、窄通道（门洞）仍可通过、重规划成功率不劣化。

### 第 5 步：软约束 SFC 正确性（硬约束前的安全网）
- **做**：P1 过渡版（走廊裁剪到 horizon 前缀再映射）→ P6（A* 窗口逐级放大）→ P8（nudge 回写+goal 回传）→ P4（收敛后并集语义走廊校验，先只打日志）。
- **验证**：远目标场景 SFC 代价方向正确（RViz）；U 型障碍能出走廊；端点贴障碍时走廊不穿障；P4 日志给出违反量基线。

### 第 6 步：硬约束改造 a——走廊/轨迹对齐
- **做**：A* 仍 start→final_goal（保全局性），取 **horizon 长度前缀**生成走廊；**local target = 前缀末端**（天然在末段多面体内，顺带修好 local target 选取）；pieceN 每次重规划动态 = 多面体数（当前被 computePlanningParams 固定为 6）。
- **验证**：每次重规划打印 pieceN == polyN；local target 恒在末段多面体内。

### 第 7 步：硬约束改造 b——forwardP 变量消除（主要工程量）
- **做**：`processCorridor` 相邻多面体交集顶点枚举（`gcopter_geo/` 已有 enumerateVs/quickhull）+ `forwardP`/`backwardP`/`backwardGradP` 接入 EGO 现有 L-BFGS 回调，替换 `sfcGradCostP` 映射。⚠️ 工作量集中在梯度链接入与 pieceN 动态化，勿低估排期。
- **验证**：单元级——随机 xi 经 forwardP 输出恒在交集内；优化收敛率不低于软约束基线；第 5 步的违反量日志归零。

### 第 8 步：回退与校验闭环（H5）
- **做**：交集非空（enumerateVs 成功）前置校验，失败/FIRI 空洞 → 干净回退软约束或纯 ESDF（旧 `sfcGradCostP` 路径保留）。
- **验证**：人为制造 FIRI 失败段，确认回退无崩溃、行为与现状一致。

### 第 9 步：unknown 分域（H4，覆盖 P3/P31）+ 残余 δ 决策
- **做**：走廊内 unknown/图外查询放行，走廊外或无走廊（回退分支）保守；若第 2 步实测有边界误报，加走廊内缩 δ≤0.05。
- **验证**：轨迹尾段穿 unknown 不再误报；回退模式行为不变；门洞仍可通行。

### 第 10 步：稳健性收尾（可与 6–9 并行排期）
- **做**：P7 定稿方案（持续悬停 + isCmdHalted + 耗时监控）；P11（复核意图+补赋值）；P17（先复核再修）+ P13/P14；P10（线程收敛，低配 CPU 部署前必做）；P12（min 上限）；其余低危按 3.4 表顺手处理。

### 第 11 步：端到端验证
- **A/B 对比**：纯局部 ESDF vs SFC 硬约束——目标到达率、重规划次数、最小离障距离、U 型场景成功率、单次规划耗时分布（对照 0.5s 心跳预算）。
- **回归**：`sfc/enabled=false` 行为与 ego-planner-v3 一致（第 1 步修的通用 bug P2/P5/P9 除外，确认无副作用即可，不要求逐帧一致）。
