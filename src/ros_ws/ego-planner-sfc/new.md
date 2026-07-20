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
