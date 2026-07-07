# src/tools/targets_generator — 飞行目标点生成

> 为不同飞行模式生成目标点序列,供采集时驱动无人机。由 `src/scripts/targets_generator.sh` 调度(如 `nav` 模式)。

## 定位

采集阶段的"航线大脑":分析场景(可行区域/尺度约束),按飞行模式产出一串目标点,交给 `goal_sender` → gcopter 优化飞行。

## 文件组成(按飞行模式)

- `navigation_target.py` — **导航**模式,当前唯一成熟/最大的实现(含场景可行性分析:体积/扁平度/高度/重叠阈值等)。
- `tracking_target.py` — 跟踪;`traverse_target.py` — 穿越;`orbit_target.py` — 环绕。
  (三者体量相近,像同一模板派生。)
- `aerobatic_target.py` / `pattern_target.py` / `roaming_target.py` — **空文件占位**,尚未实现(特技 / 图案 / 漫游)。

## 障碍地图(与 gcopter 严格一致)

`navigation_target.py` 读**两份** `.occ`(由 `voxel_octree.py` 产出,缺失则现场调 `convert` 补齐):

- `3dgs.occ`(原始)— 供可视性射线追踪 / 起点脚下支撑面判断(需真实几何)。
- `3dgs_inflated.occ`(预膨胀)— 供 `is_point_safe` 等安全检查。**不再自己膨胀**(已删 `inflate_grid` 与 scipy 依赖),直接共读 gcopter 用的同一份膨胀图 → 膨胀障碍模型与栅格相位逐格一致(详见根 `CLAUDE.md` 的「src/ros_ws/gcopter」章节,与 `src/tools/splat-transform_tools/README.md`)。

> `clearance_voxels`(目标点周围额外 ±2 体素净空,≈+0.5m)**保留**:这是叠加在膨胀图之上的有意安全裕度,防止优化器把目标点推进墙,与"膨胀图一致"不冲突。

## 现状提醒

多数模式是占位或模板派生,**navigation 是实际主力**。若要理解目标点如何生成,直接看 `navigation_target.py`。
