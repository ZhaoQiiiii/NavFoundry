# 统一序列数据格式

`pipelines/scene2data` 与 `pipelines/video2data` 输出的每个 sequence 都遵循同一套合同，
公共 reader/loader 位于 `shared/sequence_data/`。它只依赖
Python >=3.10 与 NumPy，不导入任一 pipeline 的 runtime、ROS、模型或 Web。

## 1. Sequence 目录

```text
<sequence>/
├── depth.npy        # (N,H,W) float32，米；NaN 为无效值
├── trajectory.npz   # p/q 必需；v/a/j/intrinsics/native_intrinsics/source_frame_indices 可选
├── timestamps.npy   # (N,) float64，秒，严格递增
├── meta.json        # 统一语义字段
├── record.json      # 统一记录；schema=zero-foundry/sequence，status=ok，最后写入
└── rgb.npy          # 可选，uint8 [N,H,W,3]
```

不再生成或读取独立 goal 文件；统一 reader 只接受 `zero-foundry/sequence`。

### depth.npy

- dtype 固定 `float32`，单位为米。
- 有效值必须有限且 `> 0`；`NaN` 表示无效；拒绝 `Inf`。
- 形状 `(N,H,W)` 与帧数一致。

### trajectory.npz

必需字段：

| 字段 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `p` | `(N,3)` | `float64` | 位置，sequence 局部世界系，米 |
| `q` | `(N,4)` | `float64` | 姿态，wxyz，单位范数，相邻符号对齐 |

可选字段：

- `v`/`a`/`j`：`(N,3)` `float64`，速度/加速度/jerk。
- `intrinsics`/`native_intrinsics`：`(N,3,3)` `float64`，焦距为正。
- `source_frame_indices`：`(N,)` `int64`，非负、相邻递增 1。

坐标系约定：每条 sequence 写出前归一化到 sequence 局部世界系，首帧满足
`p=[0,0,0]`、`q=[1,0,0,0]`。`meta.world_from_sequence` 是 4x4 矩阵，把局部坐标变换回
producer 原始世界系（例如 scene2data 的场景世界或 video2data 的 ViPE 估计系）。
不同 sequence 的局部坐标不能默认属于同一世界域。

### timestamps.npy 与时间语义

- `timestamps.npy` 统一为 `float64` 秒、严格递增。
- 不强制重采样：scene2data 通常为 30Hz 均匀网格，video2data 保留源视频 PTS。
- `meta.time_sampling` 取值 `"uniform"` 或 `"source_pts"`，`meta.fps` 为实测值。

### meta.json

顶层字段固定为：

```json
{
  "depth_scale_m": 1.0,
  "depth_invalid_value": "nan",
  "timestamps_unit": "seconds",
  "time_sampling": "uniform",
  "fps": 30.0,
  "state_frame": "world",
  "coordinate_domain": "scene:InteriorGS/scene_a",
  "pose_subject": "body",
  "subject_axes": "unspecified",
  "reference_axes": "unspecified",
  "orientation_order": "wxyz",
  "orientation_semantics": "reference_from_subject",
  "scale_status": "simulator_metric",
  "ground_truth_fields": ["depth", "p", "v", "q"],
  "state_sources": {"p": "simulator_odom", "q": "simulator_odom"},
  "world_from_sequence": [[1, 0, 0, 0], [0, 1, 0, 0],
                          [0, 0, 1, 0], [0, 0, 0, 1]],
  "camera": {
    "width": 640,
    "height": 480,
    "intrinsics_source": "meta_camera",
    "body_extrinsics": null
  }
}
```

- `camera.intrinsics_source` 为 `"trajectory"`、`"meta_camera"` 或 `"unavailable"`；
  为 `meta_camera` 时 `camera.K` 存在并广播到统一 reader 的 `trajectory.intrinsics`。
- `camera` 可保留 `frame_id/K/D/R/P/pitch_deg/pitch_source/native_intrinsics_space`
  等扩展字段；`body_extrinsics` 必须为 null。
- `state_sources` 必须覆盖 `p/q` 及实际存在的 `v/a/j`；值为非空来源说明。
- producer 语义值不同但字段结构相同：scene2data 使用 `simulator_metric`，video2data
  使用 `predicted_metric`；`pose_subject` 分别为 `body`/`camera`。

### record.json

必需字段：

```json
{
  "schema": "zero-foundry/sequence",
  "status": "ok",
  "producer": "video2data",
  "sequence_id": "sequence_<id>",
  "coordinate_domain": "domain_1",
  "frames": 120,
  "record_color": false,
  "files": {
    "depth.npy": {"bytes": 1, "sha256": "<64hex>"},
    "trajectory.npz": {"bytes": 1, "sha256": "<64hex>"},
    "timestamps.npy": {"bytes": 1, "sha256": "<64hex>"},
    "meta.json": {"bytes": 1, "sha256": "<64hex>"}
  }
}
```

- `files` 必须恰好列出全部必需数据文件及存在的 `rgb.npy`，逐项核对字节数与 SHA-256。
- `record.json` 是完成标记，最后写入；无 `record.json` 或 `status != ok` 的目录不算完整 sequence。
- 允许 preserves producer 扩展字段：video2data 的 `source_sha256/source_frame_range/
  analysis_window_id`，scene2data 的 `dataset/scene/group_id/target_index/target_type/
  config/renderer/simulator/exit_code` 等。`coordinate_domain` 必须与 meta 一致。

## 2. 公共 Reader 与训练 Loader

```python
from shared.sequence_data import (
    load_sequence,
    load_sequence_dataset,
    read_depth_m,
    validate_sequence,
)

report = validate_sequence("/path/to/sequence")   # {passed, errors, schema, frames}
sequence = load_sequence("/path/to/sequence")     # 完整语义视图
depth = read_depth_m(sequence, [0, 1])            # float32 [B,H,W] 米，无效为 NaN

dataset = load_sequence_dataset("/path/to/dataset")
for item in dataset:
    print(item["sequence_id"], item["depth"].shape, item["p"].shape)
```

`load_sequence_dataset(root)` 递归发现所有 `record.json` 为
`zero-foundry/sequence` 且 `status=ok` 的 sequence，不依赖各自 pipeline 的
`dataset.json` / `records.json` 布局。`SequenceDataset[index]` 返回统一 NumPy 视图：

```python
{
    "sequence_id", "directory",
    "depth", "depth_valid", "timestamps",
    "p", "q", "v", "a", "j", "intrinsics", "rgb",
    "meta", "record",
}
```

`depth_valid` 为 `isfinite(depth) & (depth > 0)`；缺失的可选字段为 `None`。loader 不导入
torch，可直接作为 `torch.utils.data.Dataset` 使用。

## 3. 边界

- scene2data 与 video2data 保持独立运行环境，不互相 import；只通过同一落盘合同对齐。
- 统一格式不等于统一物理精度：`scale_status`、`ground_truth_fields`、`pose_subject`
  等字段保留来源语义，训练时按需筛选或归一化。
- 不生成训练窗口、State–Goal、动作标签或导航 goal；这些属于下游训练流程。
