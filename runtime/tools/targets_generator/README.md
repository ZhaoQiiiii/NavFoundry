# runtime/tools/targets_generator — 飞行目标点生成

> 为不同飞行模式生成目标点序列,供采集时驱动无人机。由 `scripts/utils/targets_generator.sh` 调度。

## 定位

采集阶段的"航线大脑":分析场景(可行区域/尺度约束),按飞行模式产出一串目标点,交给 `goal_sender` → gcopter 优化飞行。

## 文件组成

```
targets_generator/
├── main.py                 ← 统一入口, 调度所有飞行模式
├── utils.py                ← 共享工具模块 (occ / labels / bbox / floor_plan)
├── modes/                  ← 飞行模式实现
│   ├── object_target.py    — 导航模式 (主力), 基于语义标签的物体目标
│   ├── point_target.py     — 随机航点模式
│   ├── orbit_target.py     — 环绕模式, 绕物体做圆周观测
│   └── *_target.py         — 占位 (tracking / traverse / aerobatic / pattern / roaming / bypass)
└── README.md
```

### 统一入口: `main.py`

```bash
python3 main.py --mode object --groups-num 10 --targets-num 5 --scene-path ... --tasks-path ... --start-id 0
```

支持 `--mode object | point | orbit`。各模式文件仅保留类定义, 循环 / 进度条 / 文件写入由 `main.py` 统一管理。

循环逻辑: `neighbor_check` 逐轮递减 (默认 1→0), 每轮连续失败 200 次自动切换下一轮。point 模式不含可视性检查, 单轮运行。

### utils.py — 共享工具模块 (各模式复用)

| 区块 | 职责 | 主要函数 |
|------|------|----------|
| occ_map | 体素栅格 IO/查询 + 安全检查 + 可视性射线 | `load_occ_grid`, `world_to_grid`, `trace_ray_3d`, `is_point_safe`, `check_visibility` |
| labels | 标签数据 IO 与清洗 | `read_labels_data`, `clean_labels_data` |
| bbox | 包围盒几何计算 | `get_bbox_coords`, `get_bbox_center`, `check_bbox_inside`, `extract_bbox_ranges`, `calc_disturb` |
| floor_plan | 2D 语义平面图 | `plot_floor_plan` |
| distance | 动态距离约束 | `calc_distance_constraints` |

### mode/*.py — 飞行模式 (仅类定义, 无 main)

| 模式 | 任务类型 | 目标点 | 关键特性 |
|------|----------|--------|----------|
| **object** | 离散 | 5 (默认) | 起点采样 + 低频回溯 + 6 重检查 (含可视性) |
| **point** | 离散 | 5 (默认) | 在 label 并集 2D 范围内随机采样 |
| **orbit** | 离散 | 4~12 (自适应) | 饶物体同心圆 + 高度层扫描 |

三个模式统一构造签名: `__init__(self, labels_data, targets_num, grid_ctx)`。

导入方式:

```python
from modes import object_target, point_target, orbit_target

generator = object_target.ObjectTarget(raw_labels, targets_num, grid_ctx)
```

## 障碍地图 (与 gcopter 严格一致)

地图加载由 `utils.load_occ_grid()` 统一提供。读**两份** `.occ` (由 `voxel_octree.py` 产出,缺失则现场生成):

- `3dgs.occ` (原始) — 供可视性射线追踪 (`trace_ray_3d`,需真实几何)。
- `3dgs_inflated.occ` (预膨胀) — 供 `is_point_safe` / 起点自由体素 / 脚下支撑面判断 (`check_ground_below`)。**不再自己膨胀** (已删 `scipy` 依赖),直接共读 gcopter 用的同一份膨胀图 → 膨胀障碍模型与栅格相位逐格一致。

> `is_point_safe` 的 `clearance_voxels` 参数 (默认 1,即 ±1 体素邻域 ≈ 3×3×3) **保留**: 这是叠加在膨胀图之上的有意安全裕度,防止 optimizer 把目标点推进墙,与"膨胀图一致"不冲突。

> `clean_labels_data` 的五个阈值 (`volume_thr` / `flat_thr` / `height_thr` / `cover_thr` / `banned_labels`) 已参数化,默认值与原先一致,调用方可按需覆盖。

## 导航参数

| 参数 | 默认值 | 来源 | 用途 |
|------|--------|------|------|
| `DEFAULT_HEIGHT_RANGE` | `[1.0, 2.0]` | `utils.py` | 起点随机采样 & 目标点 Z 截断共用 |
| `DEFAULT_START_STRIDE` | `3` | `utils.py` | 起点候选池采样步长 |
| `DEFAULT_START_POOL_ROUNDS` | `3` | `utils.py` | 起点池循环复用轮数 |
| 距离区间 | 动态 `[1.0~3.0, 5.0~10.0]` | `calc_distance_constraints` | 按场景占据率动态调整 |
| 扰动 | 动态 `[0.10, 0.20]` | `calc_disturb` | 按物体 2D bbox 对角线动态计算 |

## 可视性检查

`check_visibility`: 从观测点射向目标 bbox 的 **9 条射线** (中心 + 8 个顶点), DDA 步进时按 `neighbor_check` 检查 (2r+1)³ 邻域占据, **任意一条通过即判可见**。`neighbor_check` 值取自 `utils.DEFAULT_NEIGHBOR_CHECK` (默认 1), 由 `main.py` 动态调控 (1→0 逐轮递减)。

## 平面图生成 (两阶段)

1. `plot_floor_plan(labels_data, highlighted_ids)` → 临时 pickle (utils.py,纯场景 bbox 多边形)
2. `render_floor_plan(targets_path, base_pickle, final_pickle, png, scene_name)` → png + 最终 pickle (各 mode 类方法,叠 path 图层)
3. 临时 pickle 用完即删 (`os.unlink`)
