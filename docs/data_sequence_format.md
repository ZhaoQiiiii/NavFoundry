# 统一序列数据格式

`pipelines/sequence_data/` 是 scene2data 样本与 video2data 连续序列的公共只读
reader。它只依赖 Python >=3.10 与 NumPy，不导入任一 pipeline、ROS、模型或 Web。
本文件描述 reader 接受的两种落盘格式，以及它返回的统一语义视图。

## 1. 目录布局

### scene2data（既有格式，未改动）

```text
<sample>/
├── depth.npy        # (N,H,W) uint16，毫米；0 表示无效
├── trajectory.npz   # p/v/a/j [N,3] float32，q [N,4] float32（wxyz）
├── timestamps.npy   # (N,) float64，秒
├── goal.json        # 实际任务目标
├── meta.json        # 六个固定字段
├── record.json      # schema=zero-foundry/sample-v1, status=ok
└── rgb.npy          # 可选，uint8 [N,H,W,3]
```

### video2data（新格式，显式导出）

```text
<sequence>/
├── depth.npy        # (T,H,W) float32，米；NaN 表示无效
├── trajectory.npz   # p/q float64；可选 v/a/j、intrinsics、native_intrinsics
├── timestamps.npy   # (T,) float64，原始源 PTS，秒
├── meta.json        # 严格 JSON，不使用 NaN 数值
├── record.json      # schema=zero-foundry/sequence-v1, status=ok
└── rgb.npy          # 仅 record_color=true，uint8 [T,H,W,3]
```

## 2. 公开 API

```python
from sequence_data import validate_sequence, load_sequence, read_depth_m
```

| 接口 | 行为 |
| --- | --- |
| `validate_sequence(directory)` | 返回 `{passed, errors, schema, frames}`；只检查，不写文件，不抛异常。 |
| `load_sequence(directory)` | 合同通过时返回统一视图；否则抛 `ValueError`，消息包含全部问题。 |
| `read_depth_m(sequence, rows)` | 按行返回 `float32 [B,H,W]` 米制深度；无效像素为 NaN；非法行号抛 `ValueError`。 |

`load_sequence` 返回：

```python
{
    "schema": "zero-foundry/sample-v1" | "zero-foundry/sequence-v1",
    "sequence_id": str,
    "directory": Path,          # 解析后的绝对路径
    "timestamps": np.ndarray,   # float64 [T]
    "trajectory": {
        "p": np.ndarray, "q": np.ndarray,
        "v"/"a"/"j": 可选,       # 原样保留，不补零
        "intrinsics": np.ndarray | None,
        "source_frame_indices": np.ndarray | None,
        "native_intrinsics": 可选,
    },
    "meta": dict,               # 统一语义视图，见 §5
    "goal": dict | None,        # 仅 scene 有任务目标
    "rgb_path": Path | None,
    "depth_path": Path,
}
```

`sequence_id` 在 sequence-v1 中来自 `record.sequence_id`；scene 样本没有该字段，
回退为目录名。reader 不依赖当前工作目录，整目录搬移后仍可读取。

## 3. 深度

| 来源 | dtype | 编码 | 无效值 |
| --- | --- | --- | --- |
| scene | `uint16` | 毫米，reader 乘 0.001 | 0 → NaN |
| sequence-v1 | `float32` | 米 | NaN |

两种来源的有限有效值必须大于 0；sequence-v1 额外拒绝 Inf。`read_depth_m` 按行
读取，不复制完整米制深度；`depth.npy` 的原始数组不被修改。

## 4. 时间与轨迹

- `timestamps.npy`：float64、有限、严格递增。video 序列直接保存源 PTS，不平移
  到零、不重采样、不强制 30 Hz；scene 的 fallback 时间轴原样保留。
- `trajectory.npz` 公共核心：`p [T,3]` 与 `q [T,4]`。`q` 为 wxyz、
  `reference ← subject`、单位范数（误差 1e-4）、相邻符号对齐。
- scene 的 p/v/a/j/q 为 float32，来自仿真 odom 与差分；video 的 p/q 为 float64。
- `v/a/j` 可选：存在才返回，缺失不补零、不伪造。video 基础导出不生成导数。
- video 的 `source_frame_indices` 为 int64、非负、相邻差 1，并与
  `record.source_frame_range` 的半开区间一致。
- `intrinsics` 可选 `[T,3,3]`，对应 depth 像素网格，焦距为正。scene 由
  `meta.camera.K` 广播；video 无内参证据时为 `None`，不填单位阵。
- `native_intrinsics` 可选，仅表示未经验证的原始 K，不作为投影内参。

## 5. 统一 meta 视图

`meta` 是 reader 归一后的语义视图，原 `meta.json` 文件不变。两条来源的字段：

| 字段 | scene | sequence-v1 |
| --- | --- | --- |
| `depth_scale_m` / `depth_invalid_value` | 0.001 / `"zero"` | 1.0 / `"nan"` |
| `timestamps_unit` | `"seconds"` | `"seconds"` |
| `time_sampling` | 实测均匀网格为 `"uniform"`，否则 `"observed"` | `"source_pts"` |
| `fps` | 实测值；单帧为 null | 实测值 |
| `state_frame` | `"world"` | `"estimated_world"` |
| `coordinate_domain` | `state_frame` | 独立轨迹域 ID |
| `pose_subject` | `"body"` | `"camera"` |
| `subject_axes` / `reference_axes` | `"unspecified"` | `"OpenCV_right_down_forward"` / `"unspecified"` |
| `orientation_order` / `orientation_semantics` | `"wxyz"` / `"reference_from_subject"` | 同左 |
| `scale_status` | `"simulator_metric"` | `"predicted_metric"` |
| `ground_truth_fields` | `["depth","p","v","q"]` | `[]` |
| `state_sources` | p/v/q=`simulator_odom`，a/j=`finite_difference` | p/q=`vipe_estimated`，可选导数需声明来源 |
| `goal_kind` | `"task"` | `"unavailable"` |
| `camera` | 原相机合同 + `intrinsics_source="meta_camera"`、`body_extrinsics=null` | width/height、`intrinsics_source`、`body_extrinsics=null` |

video 的 `goal` 恒为 `None`；`camera_proxy` 不会被提升为 body state，
`predicted_metric` 不会升级为 ground truth。

## 6. record 与校验

- schema 由 `record.schema` 严格识别；未知或缺失拒绝，不依据缺字段猜格式。
- scene：要求 `depth/trajectory/timestamps/goal/meta/record` 六个文件、
  `record.status=ok`、`exit_code=0`、原有相机合同与行数/时间/fps 校验。
  scene 不要求历史 record 增加文件哈希。
- sequence-v1：要求至少两帧；`record.files` 必须恰好列出全部数据文件
  （不列 `record.json` 自身），逐项核对字节数与 SHA-256；record 的
  `sequence_id/source_sha256/source_frame_range/analysis_window_id/
  coordinate_domain/frames/record_color` 参与校验。
- 所有 `record.files` 路径必须是目录内相对路径；绝对路径、`..` 与经软链逃逸
  的路径被拒绝。
- `record.status=ok` 只表示序列数据完整，不代表任务完成或训练准入。

## 7. 边界

reader 不生成窗口、`samples.npz`、`state_goal` 或动作标签；不判断窗口可训练性；
不把视频的 clip 尾帧当作任务目标；不把相机位姿转换为机体位姿；不从被截断的旧
归一化深度反推完整深度。训练窗口与 State–Goal 由后续 ZeroWAM 项目决定。

## 8. 生成、验证与复核 sequence-v1

导出格式由统一配置的 `export.data_format` 显式选择；缺省 `phase1-v1` 保持旧行为。
下面是完整 run 配置（如 `extends: base.yaml` 的示例）中的 `export` 段：

```yaml
export:
  data_format: sequence-v1      # phase1-v1（缺省）| sequence-v1
  export_color: false
```

`pipelines/video2data/configs/example.yaml` 给出了一个可用的 `extends: base.yaml`
示例。切换格式不会切换默认值，也不会原地迁移或改写历史包。

### 从已完成的视频 run 纯导出

```bash
# 方式一：完整 run 配置（--run-config 会读取其中的 export 段）
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id <uuid> \
  --output-root /absolute/output --run-config /absolute/sequence_run_config.yaml

# 方式二：旧扁平导出策略（--config 直接读取顶层键）
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id <uuid> \
  --output-root /absolute/output --config /absolute/sequence_policy.json
```

`--config` 的扁平策略形如：

```json
{"data_format": "sequence-v1", "export_color": false}
```

注意不要把 run 配置的嵌套 `export:` 段直接交给 `--config`；那种文件应使用
`--run-config`，否则会按缺省 `phase1-v1` 导出。

纯导出只读取该 run 自己的 `results.json`、阶段回执、`publication.json` 与预测
产物，不调用模型、不重新推理、不构造训练窗口。旧预测缺少 `image_geometry`
receipt 时仍可导出 depth/p/q：原 K 只写入 `native_intrinsics` 并标记
`unverified`，`intrinsics_source=unavailable`；`export_color=true` 会以
`image_geometry_unverified` 拒绝本次导出。

### 验证与复核

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  verify --dataset-dir /absolute/output/dataset_<id>

PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/review/serve_dataset.py \
  --dataset-dir /absolute/output/dataset_<id> --port 18140
```

`verify` 按根 schema 路由到 sequence verifier，逐层核对根库存、index 库存、
record 文件哈希、数组合同、行数、来源范围、报告证据与未列出文件。复核页面在
sequence 模式下显示 sequences/frames 统计，隐藏 sample 选择与 State–Goal，保留
clip、帧、RGB（存在时）、轨迹、报告和意见操作；`/api/sample` 返回
`409 sample_derivation_not_available`。

### 根状态与退出码

| 状态 | 含义 |
| --- | --- |
| `artifact_complete` | 包内库存与合同已通过独立验证 |
| `processing_complete` | 本次 run 的处理快照完整 |
| `sequence_available` | 至少一个有效 sequence |
| `training_eligible` | 恒为 false；只代表数据完整 |

两个 CLI 共用退出码：`0`=处理完整且至少一个有效 sequence；`1`=处理未完整或零
有效 sequence（仍生成诊断包）；`2`=配置/合同/验证错误。

### 公共 reader

```bash
PYTHONPATH=pipelines:. .venv/bin/python - <<'PY'
from sequence_data import load_sequence, read_depth_m
sequence = load_sequence("/absolute/output/dataset_<id>/sequences/video_<sha>/clip_<id>")
rows = read_depth_m(sequence, [0, 1])     # float32 [B,H,W] 米，无效像素 NaN
print(sequence["timestamps"], sequence["trajectory"]["p"].shape)
PY
```

后续 ZeroWAM 的窗口/State–Goal/动作策略边界见
[ZeroWAM 序列接入交接](zerowam_sequence_handoff.md)。
