# Scene2Data 数据格式

## 1. 原始采集数据

每个目标点一个目录：

```text
<scene>/<group>/<target>/
├── rgb.npy          # 可选；record_color=true 时存在
├── depth.npy
├── state.npy
├── quat.npy
├── timestamps.npy
├── meta.json
├── expert.npz
├── events.jsonl
├── README.txt
├── saver_result.json
└── recording.json / frames.jsonl   # WAM 开启时
```

| 文件 | 形状 | 类型 | 说明 |
|---|---|---|---|
| `rgb.npy` | `(F,H,W,3)` | `uint8` | RGB 顺序，不缩放 |
| `depth.npy` | `(F,H,W)` | `uint16` | 毫米，原始分辨率 |
| `state.npy` | `(F,12)` | `float32` | 世界系 `p(3), v(3), a(3), j(3)` |
| `quat.npy` | `(F,4)` | `float32` | `wxyz`，world ← body |
| `timestamps.npy` | `(F,)` | `float64` | 秒，来自 odom header |
| `meta.json` | — | — | `scene_id`、`group_id`、`target_index`、`v_cmd_mps`、`fps`、`state_frame`、`quat_order`、`camera` |
| `expert.npz` | — | — | `ctrl_pts_world (M,8,3)`、`replan_time (M,)`、`start_time (M,)`、`horizon_s (M,)`、`valid (M,)`、`fit_residual (M,)` |

`meta.json.camera` 保存实际 `K/D/R/P`、`width`、`height`、`pitch_deg`、`pitch_source`。`fps` 是同一连续段内正时间间隔中位数的倒数，不把 continuous 模式 cycle 间停顿时计入。

`events.jsonl` 保存 goal/plan 事件；goal 无论 WAM 是否开启都会写，索引从 `details.effective` 或最后一条带位置的 goal 读取。`recording.json` / `frames.jsonl` 仅在 WAM 开启时生成，帧行用 `depth.npy` / `rgb.npy` + `depth_index` / `rgb_index` 引用数组。

采集约束：

- 渲染器、odom/state、DataSaver 统一按 `30 Hz`；单个目标点在内存累积，结束时一次性原子写盘。
- 缓冲区 payload 上限 `4 GiB`（含帧数组、timestamps、expert、WAM 缓存），超过则样本不可恢复失败。
- `saver_result.json(status=ok)` 最后写入，是样本已发布的唯一标记；崩溃残留数组不被 batch/WAM/索引/导航消费。
- `wam_export.clean_raw_after_export=true` 时，WAM 导出成功后删除该场景的原始采集目录；删除后无法重新导出或生成索引，默认关闭。
- 不生成 `pose.npy`、`targets.csv`、`data.csv`、`target_points.csv`、逐帧 JPG/PNG/NPZ、视频或最终 `scene_plans/`。

## 2. WAM 转换后数据

```text
data/wam/
├── splits.json
└── <export_id>/
    ├── dataset.json
    └── clips/
        └── clip_<recording_id>/
            ├── depth.npy
            ├── samples.npz
            └── phase2_samples.npz   # 可选
```

`splits.json`：`{scene_id: "train" | "validation" | "test"}`。

### `samples.npz`

| 键 | 形状 | 类型 | 说明 |
|---|---|---|---|
| `sample_ids` | `(S,)` | `str` | 样本 ID |
| `frame_indices` | `(S,9)` | `int64` | 指向 `depth.npy` |
| `timestamps` | `(S,9)` | `float64` | 9 帧相对时间 |
| `state_goal` | `(S,25)` | `float32` | `p0(3),v0(3),a0(3),j0(3),quat_wxyz(4),goal_body(3),vg(3),ag(3)`，`p0=0` |

### `phase2_samples.npz`

| 键 | 形状 | 类型 | 说明 |
|---|---|---|---|
| `sample_indices` | `(K,)` | `int64` | 指向 `samples.npz` |
| `v_cmd` | `(K,)` | `float32` | 速度指令 |
| `action_free` | `(K,5,3)` | `float32` | Bernstein `b3..b7`，body frame |
| `prev_ctrl` | `(K,8,3)` | `float32` | 上一版 8 个控制点，body frame |
| `prev_available` | `(K,)` | `bool` | 上一版轨迹是否存在 |
| `fit_position_error` | `(K,)` | `float32` | 拟合最大位置误差 |
| `fit_velocity_error` | `(K,)` | `float32` | 拟合最大速度误差 |
| `fit_acceleration_error` | `(K,)` | `float32` | 拟合最大加速度误差 |

### `dataset.json`

每个 clip 记录 `clip_id`、`depth`、`samples`、`phase2_samples`、`F`、`S`、`K`、`scene_id`、`split`、`camera`、`quality`、`files(sha256)`。

### 转换规则

- `depth.npy`：`(F,96,160) float32 [0,1]`。中心裁剪 5:3，面积重采样到 96×160，毫米转米，无效值填 20 m，再除以 20。
- 窗口：9 帧、间隔 0.2 s。30 Hz 下 Phase 1 每 6 帧取一帧；Phase 2 直接使用 30 Hz 专家轨迹，不另建 30 Hz observation。
- `state_goal`：读 `state.npy` / `quat.npy`；goal 从 `events.jsonl` 读取。
- Phase 2 门禁：`meta.json.fps >= 29.7`、实际 `camera.pitch_deg` 与 `wam_export.camera_pitch_deg` 一致、`meta.json.v_cmd_mps` 与 `wam_export.v_cmd_mps` 一致、`expert.npz` 覆盖 `[anchor, anchor+1.6 s]`。任一失败只影响 Phase 2，Phase 1 继续导出。
- Phase 2 动作：按 anchor 绝对时间选择已发布且已生效的 plan，重新求值 `[anchor, anchor+1.6 s]`，在当前 body frame 中用当前 `p0/v0/a0` 约束拟合 7 阶 Bernstein，取 `b3..b7` 为 `action_free`；`prev_ctrl` 只用上一 anchor 当时可见的 plan。
