# 统一序列数据格式

`pipelines/shared/sequence_data/` 是 scene2data 样本与 video2data 连续序列的公共只读
reader。它只依赖 Python >=3.10 与 NumPy，不导入任一 pipeline、ROS、模型或 Web。
本文件描述 reader 接受的两种落盘格式，以及它返回的统一语义视图。

## 1. 目录布局

### scene2data（正式 flat，兼容旧 grouped）

```text
<scene>/group_001_target_001/     # 最低层就是一个 sequence
├── depth.npy        # (N,H,W) uint16，毫米；0 表示无效
├── trajectory.npz   # p/v/a/j [N,3] float32，q [N,4] float32（wxyz）
├── timestamps.npy   # (N,) float64，秒
├── goal.json        # 实际任务目标
├── meta.json        # 六个固定字段
├── record.json      # schema=zero-foundry/sample-v1, status=ok, 可选 sequence_id
└── rgb.npy          # 可选，uint8 [N,H,W,3]
```

组号/目标号最少三位补零、不设上限；`group_id` 支持非负整数，连续任务
`target_index=null` 写作 `group_<组号>_continuous`。旧布局
`<scene>/<group>/<target>/` 仍可读取和续采；flat 与 grouped 无重复身份时合并发现，
同一身份多个已发布副本会报布局冲突。`record.sequence_id` 优先作为逻辑身份，
缺失时 reader 回退为目录名。读取兼容不等于已自动迁移；迁移用
`migrate_scene_layout.py`（默认 dry-run）。

### video2data（唯一导出格式）

包根是 `dataset_<id>/`；每个来源一个 `video_<sha256>/`，来源下每个连续序列一个
`sequence_<24hex>/`：

```text
dataset_<id>/
├── index.html                       # 全视频总览（导出时冻结）
├── manifest.json
├── dataset.json                     # 根相对路径的来源/序列索引
├── assets/                          # 总览与复核共享资源
├── reports/
│   ├── summary.json
│   └── duplicates.json
└── video_<sha256>/
    ├── source.json
    ├── reports/
    │   ├── summary.json
    │   ├── stages/<stage>.json
    │   └── evidence/<range_id>/<file>
    ├── review/
    │   ├── index.html
    │   └── decisions.jsonl
    └── sequence_<24hex>/
        ├── depth.npy        # (T,H,W) float32，米；NaN 表示无效
        ├── trajectory.npz   # p/q float64；可选 v/a/j、intrinsics、native_intrinsics
        ├── timestamps.npy   # (T,) float64，原始源 PTS，秒
        ├── meta.json        # 严格 JSON，不使用 NaN 数值
        ├── record.json      # schema=zero-foundry/sequence-v1, status=ok
        └── rgb.npy          # 仅 record_color=true，uint8 [T,H,W,3]
```

样本 record 与所有数值合同不变；`sequence_id` 仍是 `sequence_<24hex>`，路径变化
不重算逻辑身份。

## 2. 公开 API

```python
from shared.sequence_data import validate_sequence, load_sequence, read_depth_m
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

`sequence_id` 在 sequence-v1 中来自 `record.sequence_id`；scene 样本优先使用
`record.sequence_id`，旧记录没有该字段时回退为目录名。全局样本键必须包含来源
（dataset、scene/源、sequence_id），不同场景的 `group_001_target_001` 不能互相合并。
reader 不依赖当前工作目录，整目录搬移后仍可读取。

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

video2data 主流程现在只导出 sequence-v1；省略 `export.data_format` 也只导出
sequence-v1，显式 `phase1-v1` 或其他值会在启动工作流前以
`unsupported_data_format` 拒绝。旧的 phase1 训练包不再由当前工具读取或校验；
保留的是内部预测缓存（wire schema `zerofoundry-phase1-prediction-v1`），它可用
于纯导出，不需要重新推理。下面是 `export` 段：

```yaml
export:
  data_format: sequence-v1      # 可省略；唯一支持值
  export_color: false
  color_pts_tolerance_seconds: 0.04
  max_gap_factor: 1.5
  split_seed: 0
```

`history_seconds`、`history_min_points`、`pts_tolerance_seconds` 和
`frame_offsets_seconds` 属于旧训练窗口配置，出现在 YAML、overlay 或纯导出
JSON 中都会以 `training_export_options_removed` 拒绝；顶层 `contract` 以
`training_contract_removed` 拒绝。历史 sequence index 中残留的 `policy` 字段
只作为冻结 provenance 被读取，不会重新当作当前用户配置校验。

阶段 A 的过渡输出曾使用 `sequences/`；最终交付（本版本）是包根
`video_<sha>/sequence_<id>/` 与来源级 reports/review。旧 sequence-dataset-v1 包
仍可 verify/review/read，路径由 `resolve_sequence_layout` 归一到
`sequences/dataset.json`；历史包不原地搬迁。

### 从已完成的视频 run 纯导出

```bash
# 方式一：完整 run 配置（--run-config 会读取其中的 export 段）
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id <uuid> \
  --output-root /absolute/output --run-config /absolute/sequence_run_config.yaml

# 方式二：扁平导出策略（--config 直接读取顶层键）
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id <uuid> \
  --output-root /absolute/output --config /absolute/sequence_policy.json
```

`--config` 的扁平策略形如：

```json
{"export_color": false}
```

`data_format` 可写 `"sequence-v1"`，省略也是同一结果；写成 `phase1-v1` 会被
拒绝。注意不要把 run 配置的嵌套 `export:` 段直接交给 `--config`；那种文件应使用
`--run-config`。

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

`verify` 直接进入 sequence verifier，按 `resolve_sequence_layout` 归一化 v1/v2，
逐层核对根库存、index 库存、record 文件哈希、数组合同、行数、来源范围、每来源
source/reports/review 引用、证据 scope 与未列出文件；旧 phase1 根 schema 返回
`unsupported_dataset_format`，未知 schema 返回 `unknown_manifest_schema`，都不会
尝试打开 training 数组。服务根 `/` 打开冻结总览；每个来源的
`video_<sha>/review/index.html` 固定当前视频，显示 sequences/frames、帧/RGB/轨迹/
报告和 clip 意见，不再有 sample 选择或 State–Goal 面板。v2 API 为
`/api/videos/video_<sha>/{dataset,reports,frame,trajectory,decisions}`，根
`/api/dataset` 返回总览；`/api/sample` 路由已移除（404 `not_found`），sample 类型
意见返回 `unsupported_review_target`。旧 v1 包继续使用原 `/api/*` 与冻结复核页。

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
from shared.sequence_data import load_sequence, read_depth_m
sequence = load_sequence(
    "/absolute/output/dataset_<id>/video_<sha>/sequence_<id>")
rows = read_depth_m(sequence, [0, 1])     # float32 [B,H,W] 米，无效像素 NaN
print(sequence["timestamps"], sequence["trajectory"]["p"].shape)
PY
```

后续 ZeroWAM 的窗口/State–Goal/动作策略边界见
[ZeroWAM 序列接入交接](zerowam_sequence_handoff.md)。
