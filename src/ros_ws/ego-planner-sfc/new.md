# ego-planner-sfc 混合规划方案

> 短距离：纯 ESDF（ego-planner-v3 原逻辑）| 长距离：软 SFC（sfcGradCostP, wei_sfc=1000）

---

## 规则

```
if (hPolys.size() >= 3)
    → 软 SFC 约束（sfcGradCostP + ESDF 联合优化）
else
    → 纯 ESDF（ego-planner-v3 原逻辑，不启用 SFC）
```

## 关键参数

| 参数 | 值 | 说明 |
|---|---|---|
| `sfc/corridor_progress` | 2.0 | 走廊步进（原 3.0），更密 → 同样路径更多段 → 更容易过门槛 |
| H5 校验门槛 | `>= 3` | 不足 3 个多面体时回退纯 ESDF |

## 效果

- 1.2m 直线目标：走廊 1 段 → 纯 ESDF → 直线直达
- 4m 简单路径：走廊 2 段 → 纯 ESDF → 正常规划
- 6m+ 绕行/U 型障碍：走廊 3+ 段 → 软 SFC → 全局引导绕行

---

## processCorridor 移植计划（后续硬约束升级用）

> gcopter `gcopter.hpp:752-800`：hPolys（H-表示）→ vPolytopes（V-表示，含相邻交集枚举）。

### 作用

```
输入: hPolys = [P0, P1, P2, ...]  (每个是 M×4 半空间矩阵)
输出: vPolytopes = [P0, P0∩P1, P1, P1∩P2, P2, ...]
      每个是 3×k 顶点矩阵 (IOB 格式: col0=原点, col_i=基向量)
```

### 为什么需要

1. **piece↔poly 物理绑定**：每个 piece 对应一个交集多面体（waypoint 锁定在相邻两块共用区域），不再依赖序号索引
2. **shortCut 安全**：删多面体后重建交集链，保证索引正确
3. **硬约束前提**：`forwardP` 变量消除需要 V-表示多面体

### 依赖

`geo_utils::enumerateVs` + `quickhull`（已在 `gcopter_geo/` 目录中，plan_env 已在用）

### 接口

```cpp
// 新增到 poly_traj_optimizer
bool setSfcHardConstraint();  // 调 processCorridor → vPolytopes → vPolyIdx
void forwardP(xi, vIdx, vPolys, P);        // xi → waypoint (恒在交集内)
void backwardGradP(xi, vIdx, vPolys, gradP, gradXi);  // 梯度链
```

### 时机

做完 Bug 1~7 修复 + 混合方案跑通后，作为硬约束升级引入。
