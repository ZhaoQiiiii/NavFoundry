# src/tools/targets_generator — 飞行目标点生成

> 为不同飞行模式生成目标点序列,供采集时驱动无人机。由 `src/scripts/targets_generator.sh` 调度(如 `nav` 模式)。

## 定位

采集阶段的"航线大脑":分析场景(可行区域/尺度约束),按飞行模式产出一串目标点,交给 `goal_sender` → gcopter 优化飞行。

## 文件组成

### utils/ — 共享工具模块 (各模式复用)

| 模块 | 职责 | 主要函数 |
|------|------|----------|
| `map_utils.py` | 体素栅格 IO/查询 + 2D 平面图 | `load_occ_grid`, `world_to_grid`, `trace_ray_3d`, `is_point_safe`, `plot_floor_plan` |
| `bbox_utils.py` | 包围盒几何计算 | `get_bbox_coords`, `get_bbox_center`, `check_bbox_inside`, `calc_disturb` |
| `label_utils.py` | 标签数据 IO 与清洗 | `read_labels_data`, `clean_labels_data` |

导入方式 (各模式脚本中):

```python
from utils.map_utils import load_occ_grid, is_point_safe, plot_floor_plan, ...
from utils.bbox_utils import get_bbox_coords, check_bbox_inside, calc_disturb, ...
from utils.label_utils import read_labels_data, clean_labels_data
```

### 飞行模式脚本

- `navigation_target.py` — **导航**模式,当前唯一成熟/最大的实现。
  核心算法: 随机采样 + 4 重检查(bbox/距离/可视性/安全) → 生成目标点序列。
  全局参数保留在文件顶部 (仅剩 7 个导航策略相关的,label 阈值等已移入 `label_utils.clean_labels_data` 参数)。
- `tracking_target.py` — 跟踪; `traverse_target.py` — 穿越; `orbit_target.py` — 环绕。
  (三者体量相近,ROS 节点模式,当前未使用 utils 模块。)
- `aerobatic_target.py` / `pattern_target.py` / `roaming_target.py` — **空文件占位**,尚未实现 (特技 / 图案 / 漫游)。

## 障碍地图 (与 gcopter 严格一致)

地图加载由 `utils/map_utils.py` 统一提供。`load_occ_grid()` 读**两份** `.occ` (由 `voxel_octree.py` 产出,缺失则现场生成):

- `3dgs.occ` (原始) — 供可视性射线追踪 / 起点脚下支撑面判断 (需真实几何)。
- `3dgs_inflated.occ` (预膨胀) — 供 `is_point_safe` 等安全检查。**不再自己膨胀** (已删 `scipy` 依赖),直接共读 gcopter 用的同一份膨胀图 → 膨胀障碍模型与栅格相位逐格一致 (详见根 `CLAUDE.md` 的「src/ros_ws/gcopter」章节)。

> `is_point_safe` 的 `clearance_voxels` 参数 (默认 2,即 ±2 体素邻域 ≈ +0.5m) **保留**: 这是叠加在膨胀图之上的有意安全裕度,防止 optimizer 把目标点推进墙,与"膨胀图一致"不冲突。

> `clean_labels_data` 的五个阈值 (`volume_thr` / `flat_thr` / `height_thr` / `cover_thr` / `banned_labels`) 已参数化,默认值与原先一致,调用方可按需覆盖。

## 平面图生成 (两阶段)

1. `plot_floor_plan(labels_data, highlighted_ids)` → 临时 pickle (utils/map_utils.py,纯场景 bbox 多边形)
2. `render_nav_plan(targets_path, tmp_pickle, png, pickle_output, scene_name)` → png + 最终 pickle (navigation_target.py,叠 path 图层)
3. 临时 pickle 用完即删 (`os.unlink`)

## 现状提醒

多数模式是占位或模板派生,**navigation 是实际主力**。若要理解目标点如何生成,直接看 `navigation_target.py`。共享工具的使用方式见 `utils/` 各模块的 docstring。
