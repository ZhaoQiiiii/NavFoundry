# src/tools/targets_generator — 飞行目标点生成

> 为不同飞行模式生成目标点序列,供采集时驱动无人机。由 `src/scripts/targets_generator.sh` 调度(如 `nav` 模式)。

## 定位

采集阶段的"航线大脑":分析场景(可行区域/尺度约束),按飞行模式产出一串目标点,交给 `goal_sender` → gcopter 优化飞行。

## 文件组成(按飞行模式)

- `navigation_target.py` — **导航**模式,当前唯一成熟/最大的实现(含场景可行性分析:体积/扁平度/高度/重叠阈值等)。
- `tracking_target.py` — 跟踪;`traverse_target.py` — 穿越;`orbit_target.py` — 环绕。
  (三者体量相近,像同一模板派生。)
- `aerobatic_target.py` / `pattern_target.py` / `roaming_target.py` — **空文件占位**,尚未实现(特技 / 图案 / 漫游)。

## 现状提醒

多数模式是占位或模板派生,**navigation 是实际主力**。若要理解目标点如何生成,直接看 `navigation_target.py`。
