# 标准候选数据包（Candidate Bundle）v1

本文描述仓库自动输出的 WAM/VLA 共享候选数据包。它只用于检查、预览和后续人工筛选，
**不是正式训练发布**：

- 包级 `training_eligible = false`、`training_release_created = false`。
- 人工审核页面、审核操作与记录格式、训练准入规则、正式训练发布格式及其 loader 均未修改。
- 候选包不会被旧训练 loader 当作训练发布接纳；旧 loader 仍只接受发布根目录下的 `manifest.json`。

## 1. 目标树

```text
<output_root>/candidate_bundles/<bundle_id>/
├── README.md
├── dataset/
│   ├── manifest.json
│   ├── STATUS.json
│   ├── raw/<asset_id>.mp4
│   ├── clips/<sample_id>_<segment_id>.mp4
│   ├── mappings/<sample_id>_<segment_id>.jsonl
│   ├── trajectories/<sample_id>_<coordinate_frame_id>.npz
│   ├── annotations/
│   │   ├── captions/<sample_id>_<segment_id>.json
│   │   └── instructions/<sample_id>_<task_id>.json
│   ├── labels/
│   │   ├── camera_motion.npz
│   │   └── navigation_goals.npz
│   └── indexes/
│       ├── segments.jsonl
│       ├── wam_windows.jsonl
│       └── vla_tasks.jsonl
├── metadata/
│   ├── manifests/{parent,derived}/
│   ├── provenance/                 # 派生身份、配置、资格结果、geometry_checks
│   ├── model_outputs/              # annotate 回执与证据帧，可不存在
│   ├── evidence/                   # 父包 outputs/ 四件套与 qwen 证据文件
│   └── path-mapping.json
└── reports/
    ├── metrics/
    ├── logs/
    └── summary.json
```

没有内容的可选目录不创建：没有 Caption/指令时不创建 `dataset/annotations/`；没有上游模型
输出时不创建 `metadata/model_outputs/`；没有证据或日志时不创建对应目录。WAM/VLA 共用
媒体与轨迹，以不同索引表示用途，不创建空 `vla/`，也不把全部内容放进 `wam/`。

## 2. 包清单与状态

`dataset/manifest.json` 使用 `schema_version = zerofoundry-candidate-bundle-v1`，主要字段：

```json
{
  "schema_version": "zerofoundry-candidate-bundle-v1",
  "bundle_id": "candidate_70517986f347df2fa6e7f626",
  "bundle_kind": "candidate",
  "complete": true,
  "training_release_created": false,
  "training_eligible": false,
  "parent": {
    "dataset_version": "review_58037ba553b3774badfa9de847ae129a",
    "manifest_sha256": "<64 hex>"
  },
  "derived": {
    "derivation_id": "wam_70dfb76e42c34f27e155f4a3",
    "base_derivation_id": null,
    "manifest_sha256": "<64 hex>",
    "annotation": null
  },
  "exporter": {
    "version": "candidate-bundle-exporter-v1",
    "code_sha256": "<64 hex>",
    "code_files": [
      {"path": "…/candidate_bundle.py", "sha256": "<64 hex>"},
      {"path": "…/candidate_bundle_contract.py", "sha256": "<64 hex>"},
      {"path": "…/media_bundle.py", "sha256": "<64 hex>"}
    ]
  },
  "profiles": ["vla_goal3d_native_v1", "wam_camera_motion_native_v1"],
  "counts": {"samples": 1, "segments": 1, "wam_windows": 9, "vla_tasks": 1,
             "motion_labels": 72, "navigation_goals": 9},
  "indexes": {
    "segments": "dataset/indexes/segments.jsonl",
    "wam_windows": "dataset/indexes/wam_windows.jsonl",
    "vla_tasks": "dataset/indexes/vla_tasks.jsonl"
  },
  "missing": [{"kind": "model_outputs", "sample_id": "sample_1",
               "reason": "model_outputs_missing"}],
  "files": [{"path": "README.md", "size": 696, "sha256": "<64 hex>"}]
}
```

- `bundle_id` 由 layout 版本、导出器代码摘要、父 manifest SHA256 和派生 manifest SHA256
  生成，不包含输出根路径、当前时间或随机 UUID；同一代码和输入重复导出得到同一个包。
  导出器代码变化会生成新的 `bundle_id`。
- `complete` 只表示本包文件与引用完整，不表示人工审核、物理精度或训练准入通过。
- `files` 覆盖本包除 `dataset/manifest.json` 自身以外的全部文件，包括 README、STATUS、
  `metadata/` 和 `reports/`；路径均为包内相对路径。
- `STATUS.json` 从清单与派生资格结果生成，保留每个 profile 原有的 `candidate` / `eligible`
  / `reasons` 计数与原因，不手写审核结论。

## 3. 用途索引

所有读取路径相对于包根，不含绝对路径、`..` 或指向包外的符号链接。远端 URI 只能作为
来源字符串保留，不参与读取。坐标轴、内参单位、估计来源和尺度声明由 segments 行的
`coordinate_frame` 引用；`geometry_checks.json` 也按原字节复制到
`metadata/provenance/`，搬迁后可独立追溯。

`segments.jsonl`（每片段一行）：

```json
{"schema_version":"candidate-segment-v1","sample_id":"sample_1",
 "segment_id":"segment_1","asset_id":"asset_<sha256>",
 "analysis_window_id":"window_1","coordinate_frame_id":"domain_eb3b69b7859bde1e",
 "coordinate_frame":{"coordinate_frame_id":"domain_eb3b69b7859bde1e",
   "window_id":null,"origin":"source_provided_camera_estimate","backend":null,
   "camera_axes":"OpenCV_right_down_forward","pose_format":"c2w_4x4",
   "intrinsics_units":"pixels","image_size":{"width":64,"height":64},
   "scale_status":"source_native_unvalidated","scale_domain_id":"scale_<sha256>",
   "metric_ground_truth":false,"frame_range":[0,19],"valid_ranges":[[0,19]]},
 "source_frame_range":[0,20],
 "video":"dataset/clips/sample_1_segment_1.mp4",
 "mapping":"dataset/mappings/sample_1_segment_1.jsonl",
 "trajectory":"dataset/trajectories/sample_1_domain_eb3b69b7859bde1e.npz",
 "caption":"dataset/annotations/captions/sample_1_segment_1.json"}
```

`wam_windows.jsonl`（每窗口一行）。`history` / `future` 的局部帧号与 clip PTS 来自父包
真实的 `segment_*.jsonl` 映射；标签引用使用 `file + row_indices`，不改变 NPZ 行顺序：

```json
{"schema_version":"candidate-wam-window-v1","profile":"wam_camera_motion_native_v1",
 "window_id":"wam_…","sample_id":"sample_1","segment_id":"segment_1",
 "coordinate_frame_id":"domain_eb3b69b7859bde1e","split":null,
 "source_frame_range":[0,20],
 "history_frame_indices":[0,1,2,3],
 "future_frame_indices":[4,5,6,7,8,9,10,11],
 "history":[{"source_frame_index":0,"local_frame_index":0,
             "source_pts_seconds":0.0,"clip_pts_seconds":0.0}],
 "future":[{"source_frame_index":4,"local_frame_index":4,
            "source_pts_seconds":0.2,"clip_pts_seconds":0.2}],
 "labels":{"file":"dataset/labels/camera_motion.npz","row_indices":[0,1,2,3,4,5,6,7]}}
```

`vla_tasks.jsonl`（每任务一行）。每个锚点独立保存观察；最后一个历史源帧必须等于该锚点：

```json
{"schema_version":"candidate-vla-task-v1","task_id":"task_58a62a92d420d966eb68",
 "sample_id":"sample_1","coordinate_frame_id":"domain_eb3b69b7859bde1e",
 "instruction":"dataset/annotations/instructions/sample_1_task_58a62a92d420d966eb68.json",
 "goal":{…},"goals":[{…}],
 "observations":[{"anchor_frame_index":3,"segment_id":"segment_1",
   "video":"dataset/clips/sample_1_segment_1.mp4","source_frame_range":[0,20],
   "history":[{"source_frame_index":3,"local_frame_index":3,
               "source_pts_seconds":0.15,"clip_pts_seconds":0.15}],
   "goal":{…},
   "goal_labels":{"file":"dataset/labels/navigation_goals.npz","row_indices":[0]}}]}
```

- `split` 保持派生结果中的既有值；候选阶段允许为 `null`。
- native goal 的 `goal_meters = null`、`metric_ready = false` 原样保留，不做尺度修正。
- 无法映射到真实片段的窗口或锚点不会进入有效索引，而是写入
  `reports/summary.json` 的 `skipped_items`；`counts.wam_window_candidates` /
  `vla_task_candidates` 是原候选数，`counts.wam_windows` / `vla_tasks` 是可读取数。
- 标签 NPZ 复制派生文件原字节，字段、有效性、行顺序和数值不变。

## 4. 复制与生成的哈希语义

`metadata/path-mapping.json` 逐文件记录 `path`、`role`、上游 `source`、`original_sha256`、
`sha256` 和 `transform`：

```json
{"path":"dataset/clips/sample_1_segment_1.mp4","role":"clip",
 "source":{"kind":"parent","path":"artifacts/sample_1/segments/run/segment_1.mp4"},
 "original_sha256":"<64 hex>","sha256":"<64 hex>","transform":"copy"}
{"path":"dataset/indexes/wam_windows.jsonl","role":"index",
 "source":{"kind":"generated","name":"wam_windows"},
 "original_sha256":null,"sha256":"<64 hex>","transform":"generated"}
```

- `copy`：复制文件与上游字节一致，`original_sha256 == sha256`。视频与可修改 JSON 不做
  硬链接；同一原始视频按内容哈希只复制一份 `dataset/raw/<asset_id>.mp4`，同一片段被多个
  窗口/用途引用时只保存一份 `dataset/clips/<sample_id>_<segment_id>.mp4`。
- `generated`：新生成索引、轨迹 NPZ、STATUS、README、报告等，只记录自身 SHA256，
  `original_sha256 = null`，不能声称保留了上游文件哈希。
- 父包与派生 manifest 按原字节保存在 `metadata/manifests/`，作为上游证据，不改其路径或
  哈希；父包、派生目录和原始 source 文件在导出后保持字节不变。
- 已有目标复用前先校验 `bundle_id`、父/派生 manifest SHA256，并运行完整独立验包；
  身份不符或语义损坏时按 `candidate_bundle_corrupt` 拒绝，不覆盖重建。

## 5. 命令

### 推荐端到端入口

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --runtime-config /absolute/path/video-run/input_config.json \
  --derivation-config /absolute/path/derivation.json \
  --output-root /absolute/path/candidate-root
```

依次执行现有 `Workflow.execute`、`build_wam_dataset(build)`、配置了 `annotation.model`
时的 `annotate`，最后导出候选包。返回 JSON 中的 `candidate_bundle_dir` 来自导出器，
不由调用方拼接。

- 运行配置的处理 `root` 必须与 candidate 输出根分离；source 文件位于处理 root 外。
- 必要阶段 failed/blocked、`annotate.ok = false` 或导出失败时命令非零退出，不输出声明
  `complete` 的候选包，也不打包上一次成功运行冒充本次结果。
- 没有配置 `annotation.model` 时只导出 build 版本，指令缺失保持缺失，不调用模型。
- 语义 `uncertain` 和父样本 `pending` 不妨碍生成候选包；原 `uncertain`、`pending` 和
  eligible 原因保留在 `STATUS.json` 与 `metadata/provenance/derived_eligibility.json`。
- 本入口不调用 `review`、`publish_revision` 或严格训练 export。

### 仅整理已有冻结结果

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_dataset_bundle.py export \
  --review-dir <root>/published/review_<摘要> \
  --derived-dir <root>/derived/wam/<derivation_id> \
  --output-root /absolute/path/candidate-root

PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_dataset_bundle.py verify \
  --bundle-dir <output_root>/candidate_bundles/<bundle_id>
```

`export` 只读取父包与派生目录中已列清单的文件，不调用 Workflow、ViPE、VLM 或 Marquez；
`verify` 独立重算文件哈希，并交叉检查索引唯一性/引用、NPZ 行身份、帧映射与坐标域边界。
两者 stdout 都是单个 JSON；失败返回非零。

`verify` 的语义检查还包括：

- WAM：`labels.row_indices` 必须是该窗口在 `camera_motion.npz` 中的完整、无重复、同序行号
  列表；窗口 anchor 等于历史末帧，`endpoint_frame_index` 等于未来末帧，标签行 anchor
  等于索引 anchor，未来端点按行顺序与 `future_frame_indices` 一一对应。历史/未来长度
  取自派生配置，不写死 4/8。
- VLA：每个观测的 `goal_labels.row_indices` 必须完整对应 NPZ 中同 task、sample、anchor
  的有效目标行，不得重复或引用无效行；JSON 目标的 `goal_frame_index`、`units`、
  `metric_ready`、`valid`、`scale_status`、`scale_domain_id`、`sample_id` 与
  `goal_camera` / `goal_meters` / `goal_body` 逐字段和 NPZ 比较（`rtol=atol=1e-9`）。
  native 缺失只允许 JSON `null` 对应 NPZ 三元素全 NaN；部分 NaN、Inf、缺字段或非 `(3,)`
  向量均拒绝。`task.goals` 必须与各观测目标逐项一致，顶层 `goal` 仍等于首观测目标。
- 数组缺少必需字段、行长度不一致或向量形状错误时返回 `passed = false` 和错误原因，
  不以默认值补齐。

### 只读 Python 接口

```python
from video2data.tasks.conversion.dataset_export.candidate_reader import (
    load_candidate_task,
    load_candidate_window,
)

window = load_candidate_window("<bundle_dir>", "<window_id>")
task = load_candidate_task("<bundle_dir>", "<task_id>")
```

读取结果包含 `bundle_kind = "candidate"`、`training_eligible = false`，仅供检查/预览。
读取前会独立验包；移动整个包并隐藏父包、派生目录和原始 source 后仍可解码。

## 6. 边界与验收状态

- 旧入口 `pipelines/video2data/scripts/pipeline/build_wam_dataset.py` 的 build / annotate / export 语义保持不变；
  `--action export --require-eligible` 仍是严格训练发布路径，与本文的候选包导出不同。
- `publication.py`、`training_eligibility.py`、Web 审核页面和旧训练 loader 未修改。
- 真实验收依赖远端 canonical 父包与 annotate 派生目录；若远端不可用，只能记录不可用
  原因，不能把本地重排展示包当作真实导出验收通过。测试 fixture 只验证结构与行为，
  不代表物理精度或 427 窗口/3416 标签/427 目标数值。
