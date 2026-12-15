# Scene2Data 数据格式

采集层只落真实观测、真实飞行状态、最终目标与采集流程信息。窗口切分、`state_goal`、动作拟合等预处理由 ZeroWAM 负责，本模块不再生成 WAM/Phase 2 训练包。

## 1. 样本目录

每个目标点一个目录（连续任务每组一个样本）。正式布局是场景下的并列 flat 目录：

```text
<scene>/group_<组号>_target_<目标>/
├── depth.npy        # (N,H,W) uint16，毫米
├── trajectory.npz   # p/v/a/j [N,3] float32；q [N,4] float32（wxyz）
├── timestamps.npy   # (N,) float64，秒
├── goal.json        # 最终生效且实际到达的目标
├── meta.json        # 数据语义
├── record.json      # 采集流程信息与发布状态（含 sequence_id）
└── rgb.npy          # 可选；record_color=true 时存在
```

组号/目标号最少三位补零、无三位上限；组号支持非负整数，目标号为正整数。连续任务 `target_index=null`，目录名为 `group_<组号>_continuous`。旧 grouped 布局 `<scene>/<group>/<target>/` 继续可读/续采，新归档只写 flat；batch attempt 内部仍使用 grouped。

| 文件 | 形状 | 类型 | 说明 |
|---|---|---|---|
| `depth.npy` | `(N,H,W)` | `uint16` | 毫米，原始分辨率；必需 |
| `trajectory.npz` | — | — | 字段固定为 `p/v/a/j/q`，见下 |
| `timestamps.npy` | `(N,)` | `float64` | 秒，固定帧率网格 `t_first + k / fps` |
| `goal.json` | — | — | `frame`、`position(3)`、`orientation(4, wxyz)` |
| `meta.json` | — | — | `camera`、`depth_scale_m`、`timestamps_unit`、`fps`、`state_frame`、`orientation_order` |
| `record.json` | — | — | `schema`、`status`、采集流程字段、完整性计数 |
| `rgb.npy` | `(N,H,W,3)` | `uint8` | RGB 顺序，不缩放；可选 |

### trajectory.npz

| 字段 | 形状 | 类型 | 说明 |
|---|---|---|---|
| `p` | `(N,3)` | `float32` | 位置，world 系，米 |
| `v` | `(N,3)` | `float32` | 速度，world 系，米/秒 |
| `a` | `(N,3)` | `float32` | 加速度，world 系，米/秒² |
| `j` | `(N,3)` | `float32` | 加加速度，world 系，米/秒³ |
| `q` | `(N,4)` | `float32` | 姿态，wxyz，已归一化 |

- `p`、`v`、`q` 来自配对 odom；finalize 重采样后在均匀网格上重新取值。
- `a`、`j` 在 finalize 时由 `v` 沿均匀时间轴做有限差分补齐；短片段无法估计时保持零值。它们是派生估计，不是直接测量值。
- 文件通过临时文件 + `os.replace` 原子发布。

### 时间语义

- 第 `i` 行 `depth.npy`、`trajectory.npz` 各字段与 `timestamps.npy[i]` 一一对应。
- `timestamps.npy` 是固定帧率网格：`N = floor((t_last - t_first) * fps + 1e-6) + 1`，`timestamps[k] = t_first + k / fps`；`fps` 来自 `collection.capture_fps`（当前只支持 30），严格递增，finalize 时校验。
- `depth.npy` 第 `k` 行取离网格时刻最近的真实源帧；像素不做跨帧插值，源帧不够 30Hz 时允许重复，跳帧时允许丢弃。
- `p/v` 在网格时刻线性插值，`q` 做符号对齐后 SLERP；源数据仍由 `ApproximateTimeSynchronizer` 以 `0.02 s` slop 配对深度与 odom。
- 源帧数少于 2、最大间隔超过 `0.5 s` 或时长不足一个周期时，finalize 跳过重采样并保留原始时间轴；正常样本不会触发。
- 深度时间无效的帧直接拒绝，不保存。

### goal.json

```json
{
  "frame": "world",
  "position": [x, y, z],
  "orientation": [w, x, y, z]
}
```

只记录最终生效且实际到达的目标；不保存 raw 目标或目标调整历史。`trajectory.npz` 最后一行是实际到达状态，与 goal 一个是实际值、一个是参考值。连续任务每组一个样本，goal 是整条轨迹的最终目标，不能表示中间航点的逐帧监督目标。

### meta.json

```json
{
  "camera": {
    "frame_id": "camera",
    "K": [9 floats],
    "D": [5 floats],
    "R": [9 floats],
    "P": [12 floats],
    "width": 640,
    "height": 480,
    "pitch_deg": 0.0,
    "pitch_source": "identity_extrinsics"
  },
  "depth_scale_m": 0.001,
  "timestamps_unit": "seconds",
  "fps": 30.0,
  "state_frame": "world",
  "orientation_order": "wxyz"
}
```

- 顶层字段恰为这六个；`fps` 由写盘后的 `timestamps.npy` 实测，重采样后为 30，单帧为 `null`。
- `camera` 来自深度相机 CameraInfo；`orientation_order` 同时约束 `trajectory.npz` 的 `q` 和 `goal.json` 的 `orientation`。
- 不记录场景、组、目标、配置、渲染器等信息；样本格式版本 `schema` 在 `record.json`。

### record.json

```json
{
  "schema": "zero-foundry/sample-v1",
  "status": "ok",
  "dataset": "InteriorGS",
  "scene": "0001_839920",
  "group_id": "1",
  "target_index": 1,
  "sequence_id": "group_001_target_001",
  "target_type": "point",
  "v_cmd_mps": 3.0,
  "config": {"path": "pipelines/scene2data/configs/zerowam_test.yaml", "sha256": "..."},
  "renderer": "gsplat",
  "simulator": "perfect_drone",
  "created_at_ns": 1796705357929841032,
  "frames": 203,
  "rgb_frames": 0,
  "depth_frames": 203,
  "record_color": 0,
  "record_depth": 1,
  "exit_code": 0
}
```

- `status=ok` 是样本完成的唯一发布标记；只有目标到达、尾帧收尾完成、DataSaver 成功退出且完整契约（行数、goal、meta、相机）校验通过时才写 `ok`。
- 由 `run_data_saver.sh` 在所有数据文件之后写 `record.json.tmp` → `os.replace` → `record.json`；DataSaver 不写 record。
- 离散任务 `target_index` 为正整数；连续任务为 `null`。
- `sequence_id` 为可选字段；正式 flat 样本写入 `group_<组号>_target_<目标>` 或 `group_<组号>_continuous`，必须与目录名一致。旧 grouped 记录可缺该字段，读者按路径恢复。
- 失败样本可以没有 `record.json`，或写 `status=failed`；不得出现 `status=ok`。
- 所有消费者解析 JSON 字段判定状态，不依赖空格、字段顺序或固定文本；读取时不解析临时 `.tmp` 文件。

## 2. 采集约束

- 渲染器、odom/state、DataSaver 统一按 `30 Hz`；单个样本在内存累积，结束时一次性原子写盘。
- 缓冲区 payload 上限 `4 GiB`（帧数组 + timestamps），超过则样本不可恢复失败。
- 深度是必需数据：配置、环境变量覆盖和运行时都拒绝 `record_depth=false`；RGB 可选。
- `depth.npy`、`trajectory.npz` 各字段、`timestamps.npy` 行数必须一致；任一不等长都拒绝发布。
- 不生成 `state.npy`、`quat.npy`、`expert.npz`、`events.jsonl`、`frames.jsonl`、`recording.json`、`saver_result.json`、`README.txt`。
- 不再有 WAM 导出、expert 订阅或样本级 SUPER plan；导航评估目录的实验级 `events.jsonl` 继续保留。

## 3. 消费者

| 工具 | 读取 |
|---|---|
| `tools/data_collection/sample_layout.py` | 正式 flat 与 legacy grouped 的名称/身份/发布发现 |
| `tools/data_collection/sample_summary.py` | 六个数据文件；发布前即可校验，不要求已有 `record.json` |
| `tools/batch_collection/manifest.py` | `record.json(status=ok)` + summary 计数/标志（batch 内部 grouped） |
| `tools/data_manager/records_generator.py` | `record.json`；生成 `scene-records-v2` 派生汇总（`sequence_id`/`path`） |
| `tools/data_manager/migrate_scene_layout.py` | dry-run/apply 复制迁移；不修改源目录 |
| `tools/navigation_eval/prepare_crossing_case.py` | `trajectory.npz`、`timestamps.npy`、`depth.npy`、`record.json` |
| `runtime/utils/sample_retention.sh` / `runtime/scene.sh` | `record.json.status=ok`；计数走 `scene_state.py count-published` |

`prepare_crossing_case` 把 wxyz 转为 xyzw 输出。场景级 `records.json` 由 `records_generator.py` 汇总各样本的 `record.json` 生成（`derived: true`），场景结束时自动刷新、也可随时重建，不作为发布依据；发布仍以样本目录内的 `record.json(status=ok)` 为准。

## 4. 公共读取

本模块的落盘格式保持不变。训练侧或跨来源工具可以使用只读公共 reader
`pipelines/shared/sequence_data/` 读取本格式；统一字段、深度解码与跨来源差异见
[统一序列数据格式](../../../docs/data_sequence_format.md)。
