# src/tools/targets_generator — 飞行目标点生成

> 为不同飞行模式生成目标点序列,供采集时驱动无人机。由 `src/scripts/targets_generator.sh` 调度(如 `nav` 模式)。

## 定位

采集阶段的"航线大脑":分析场景(可行区域/尺度约束),按飞行模式产出一串目标点,交给 `goal_sender` → gcopter 优化飞行。

## 文件组成

### utils.py — 共享工具模块 (各模式复用)

所有函数集中在单个 `utils.py`, 分四大区块:

| 区块 | 职责 | 主要函数 |
|------|------|----------|
| occ_map | 体素栅格 IO/查询 + 安全检查 | `load_occ_grid`, `world_to_grid`, `trace_ray_3d`, `is_point_safe` |
| labels | 标签数据 IO 与清洗 | `read_labels_data`, `clean_labels_data` |
| bbox | 包围盒几何计算 | `get_bbox_coords`, `get_bbox_center`, `check_bbox_inside`, `calc_disturb` |
| floor_plan | 2D 语义平面图 | `plot_floor_plan` |

导入方式:

```python
import utils

grid_ctx = utils.load_occ_grid(scene_path)
labels = utils.read_labels_data(labels_json)
cleaned = utils.clean_labels_data(labels)
```

### 飞行模式脚本

- `navigation_target.py` — **导航**模式,当前唯一成熟的实现。
  核心算法: 随机采样 + 4 重检查(bbox/距离/可视性/安全) → 生成目标点序列。
  全局参数保留在文件顶部 (5 个): `height_range`, `start_pool_stride`, `visibility_margin`, `dist_thr`, `disturb_pos`, `max_attempts`。
- `tracking_target.py` — 跟踪; `traverse_target.py` — 穿越; `orbit_target.py` — 环绕。
  (三者体量相近,ROS 节点模式,当前未使用 utils 模块。)
- `aerobatic_target.py` / `pattern_target.py` / `roaming_target.py` — **空文件占位**,尚未实现 (特技 / 图案 / 漫游)。

## 障碍地图 (与 gcopter 严格一致)

地图加载由 `utils.load_occ_grid()` 统一提供。读**两份** `.occ` (由 `voxel_octree.py` 产出,缺失则现场生成):

- `3dgs.occ` (原始) — 供可视性射线追踪 / 起点脚下支撑面判断 (需真实几何)。
- `3dgs_inflated.occ` (预膨胀) — 供 `is_point_safe` / 起点自由体素 / 支撑面判断。**不再自己膨胀** (已删 `scipy` 依赖),直接共读 gcopter 用的同一份膨胀图 → 膨胀障碍模型与栅格相位逐格一致。

> `is_point_safe` 的 `clearance_voxels` 参数 (默认 1,即 ±1 体素邻域 ≈ 3×3×3) **保留**: 这是叠加在膨胀图之上的有意安全裕度,防止 optimizer 把目标点推进墙,与"膨胀图一致"不冲突。

> `clean_labels_data` 的五个阈值 (`volume_thr` / `flat_thr` / `height_thr` / `cover_thr` / `banned_labels`) 已参数化,默认值与原先一致,调用方可按需覆盖。

## 导航参数

| 参数 | 默认值 | 用途 |
|------|--------|------|
| `height_range` | `[1.0, 2.0]` | 起点随机采样 & 目标点 Z 截断共用 |
| `start_pool_stride` | `3` | 起点候选池采样步长 |
| `visibility_margin` | `0.1` | 可视性 bbox 扩张余量 (m) |
| `dist_thr` | `[2.5, 7.5]` | 相邻目标点距离阈值 (m) |
| `disturb_pos` | `[0.2, 0.2, 0.0]` | 目标点位置扰动默认值 (m) |
| `max_attempts` | `1000` | 最大失败尝试次数 |

## 可视性检查

`check_visibility`: 从观测点射向目标 bbox 的 **9 条射线** (中心 + 8 个顶点), **任意一条通过即判可见**。接受部分遮挡的物体,适配密集室内场景。

## 平面图生成 (两阶段)

1. `plot_floor_plan(labels_data, highlighted_ids)` → 临时 pickle (utils.py,纯场景 bbox 多边形)
2. `render_nav_plan(targets_path, tmp_pickle, png, pickle_output, scene_name)` → png + 最终 pickle (navigation_target.py,叠 path 图层)
3. 临时 pickle 用完即删 (`os.unlink`)

## 现状提醒

多数模式是占位或模板派生,**navigation 是实际主力**。若要理解目标点如何生成,直接看 `navigation_target.py`。共享工具的使用方式见 `utils.py` 各函数的 docstring。
