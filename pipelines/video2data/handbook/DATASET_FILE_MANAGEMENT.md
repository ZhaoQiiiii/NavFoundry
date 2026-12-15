# 序列 / 报告 / 复核文件管理（sequence-only）

本文描述 video2data 的正式交付：一个批次输出为来源级序列数据集包
（`sequence-dataset-v2`）。包根提供全视频总览；每个 `video_<sha>/` 保存该来源的
source.json、报告、复核页和连续序列。旧的 phase1 训练包（`zero-foundry` 根
schema）不再支持读取或校验，但已存在的 sequence-v1 包仍可 verify/review/read；
历史包不原地搬迁。内部预测缓存 `zerofoundry-phase1-prediction-v1` 保留，可用于
纯导出，不需要重新推理。

## 1. 目录

```text
dataset_<id>/
├── index.html                             # 冻结总览
├── manifest.json
├── dataset.json                           # 根相对的来源/序列索引
├── assets/dataset_index.js  dataset_review.js  dataset_review.css
├── reports/
│   ├── summary.json                       # 全输入统计
│   └── duplicates.json                    # 跨视频关系
└── video_<source_sha256>/
    ├── source.json
    ├── reports/
    │   ├── summary.json
    │   ├── stages/{register..publish,geometry,sampling}.json
    │   └── evidence/<range_id>/<file>
    ├── review/
    │   ├── index.html
    │   ├── decisions.jsonl                # 可变追加记录，初始为空
    │   └── .review.lock                   # 运行期锁，可变
    └── sequence_<id>/
        ├── depth.npy
        ├── trajectory.npz
        ├── timestamps.npy
        ├── meta.json
        ├── record.json
        └── rgb.npy                        # 可选，record_color=true
```

`video_<id>` 是原始视频完整 SHA-256；`sequence_<id>` 是一段连续可用序列，不是
训练 sample。缺失源帧、时间断点、模型失败和非有限位姿会把序列拆开；不同分析
窗口/坐标域永不合并。包内不生成 `samples.npz`、`state_goal`、`goal.json`、
`training/` 或 `sequences/` 中间层。

## 2. 身份规则

| 身份 | 规则 |
| --- | --- |
| video id | 原始视频完整 SHA-256；相同内容只保存一组数组，所有路径别名进入 sources 表 |
| sequence id | `sequence_` + 源 SHA-256、源帧半开范围、analysis window、坐标域与 `sequence-export-v1` 的摘要；路径变化不重算 |
| dataset id | 批次身份、导出规则版本与有效导出策略的摘要；纯训练窗口参数不参与，color 开关参与 |
| split | 按源视频/已知重复组分配；同一源视频的序列不会跨 `train`、`validation`、`test` |

人工复核意见不参与 sequence 或 dataset 身份。作业内的 `dataset_id` 等内部参数
不属于用户导出策略。

## 3. 序列文件合同

| 文件 | 合同 |
| --- | --- |
| `depth.npy` | float32 `[T,H,W]` 米；无效像素 NaN；不额外 resize、不截断 20 米 |
| `trajectory.npz` | float64 `p [T,3]`、`q [T,4]`（wxyz，reference←subject）；int64 `source_frame_indices`；可选 `intrinsics [T,3,3]` |
| `timestamps.npy` | float64 `[T]`，原始源 PTS，不重采样、不强制 30 Hz |
| `meta.json` | 严格 JSON；记录深度单位/无效值、时间采样、fps、坐标域、尺度与相机来源 |
| `record.json` | `schema=zero-foundry/sequence-v1`、`status=ok`、身份字段和 `files` 逐项大小/SHA-256 |
| `rgb.npy` | 仅 `record_color=true`；uint8 `[T,H,W,3]`；必须提供已验证的 `image_geometry` receipt |

`record.status=ok` 只表示序列数据完整，不代表训练准入；包级
`training_eligible=false`。视频的 `goal_kind=unavailable`，没有真实任务目标。

公共读取只依赖包内文件，目录搬移后仍可读：

```python
from shared.sequence_data import load_sequence, read_depth_m

sequence = load_sequence(
    "/path/dataset_x/video_<sha>/sequence_<id>")
sequence["timestamps"]                 # float64 [T]
sequence["trajectory"]["p"]            # [T,3]
sequence["trajectory"]["q"]            # [T,4] wxyz
rows = read_depth_m(sequence, [0, 1])  # float32 [B,H,W] 米，无效像素 NaN
```

## 4. 报告与证据

根 `reports/summary.json` 覆盖所有输入，包括 rejected、failed 和 blocked；根
`reports/duplicates.json` 保存跨视频关系。每个来源在
`video_<sha>/reports/` 下有局部 summary/stages/evidence；未知指标写 `null` 并说明
原因，不按 0 处理。阶段报告记录执行状态、阈值、指标、失败原因和证据引用；未执行
的阶段明确写 `not_executed`。

- 每来源 `geometry.json` 记录该来源序列数量/帧数、几何与内参来源；
  `native_intrinsics` 未经验证时进入拒绝原因。
- 每来源 `sampling.json` 固定为 `not_executed` / `deferred_to_training`。
- 证据按 `(video_id, range_id, filename)` 去重；同一键只有字节哈希一致时才复用，
  内容不同报 `evidence_conflict`。边界证据使用源图各自的 basename。
- 证据只写入所属来源的 `video_<sha>/reports/evidence/<range_id>/`；根报告不复制
  全批证据。被拒绝且没有有效序列的失败视频仍可有自己的 reports/review。
- 输入 `reasons` 只列非空的异常类别；`metrics.anomalies` 中的空列表仍原样保留。
- flicker 有效视图由 analysis 的硬切与时间断点派生：`raw_anomalies` 保留原始值，
  有效 `anomalies`/`status` 与 `quality_refinement.excluded_transition_frames`
  在 summary 与复核页展示。
- 报告不复制完整 artifacts、runtime 或 code bundle；模型配置去凭据；JSON 不允许
  NaN，也不嵌入绝对工作路径。

## 5. 复核服务

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/review/serve_dataset.py \
  --dataset-dir /absolute/output/dataset_<id> --port 18140
```

服务只绑定 `127.0.0.1`，服务整个包根；`/` 打开冻结总览，总览链接到每个来源的
`video_<sha>/review/index.html`。主要路由：

| 路由 | 用途 |
| --- | --- |
| `/api/dataset` | 根总览（来源列表、counts、summary、duplicates） |
| `/api/videos/video_<sha>/dataset` | 当前来源的清单、sequence `data` 视图、summary 与意见 |
| `/api/videos/video_<sha>/reports?stage=...` | 该来源单个阶段报告 |
| `/api/videos/video_<sha>/frame?clip_id=...&index=...&kind=depth` | 按需生成 PNG，不落盘 |
| `/api/videos/video_<sha>/trajectory?clip_id=...` | 轨迹 JSON（p/q 重建 c2w） |
| `/media?path=...&video=video_<sha>` | 根清单内证据/静态文件，支持 Range |
| GET/POST `/api/videos/video_<sha>/decisions` | 读取/追加该来源意见 |

v1 包继续使用原 `/api/dataset|reports|frame|trajectory|decisions` 与冻结复核页。
`/api/sample` 路由已移除（404 `not_found`）；sample 类型意见返回
`unsupported_review_target`，不落盘。复核页面只保留序列统计、帧/RGB、轨迹、
报告和 clip/报告范围意见。

人工意见只追加到所属来源的 `video_<sha>/review/decisions.jsonl`，使用该来源的
运行期锁和幂等 `request_id`；同一 `request_id` 在重复提交时复用原记录，不同来源
各自追加。意见包含 dataset/manifest 身份、video、clip 或报告范围 ID、复核人、
时间、决定和备注。`keep` 不自动授权训练。

## 6. 命令与退出码

managed run 的 runtime 配置需提供 `vipe.executable` 和 `vipe.python`（后者是能
import 官方 ViPE/OpenEXR 的解释器），并设置 `vipe.artifact_mode=depth_pose`：

```yaml
vipe:
  commit: d48641590f1431963d7b5363b7acf7dcbea6ab4d
  weights_manifest: /absolute/vipe_weights.json
  executable: /inno/workspace/vipe/.venv/bin/vipe
  python: /inno/workspace/vipe/.venv/bin/python
  artifact_mode: depth_pose
  inference_long_edge: 512
  gpus: [0, 1]
  min_free_memory_mb: 20480
  workers_per_gpu: 1
```

说明：`inference_long_edge` 只影响 ViPE 临时输入；managed 批次缺省 **512**，显式
`0` 关闭。`gpus` 必须显式列出物理 GPU（如 `[0, 1]`），不支持 `"auto"`；旧
`vipe.gpu: N` 仍可用但不能与 `gpus` 同时设置，两者都未设置时默认 `[0]`。
`min_free_memory_mb` 是每个 worker 的最小空闲显存（MiB），默认 **4096**，显式
`0` 关闭；启动窗口前要求 `free_mb >= min_free_memory_mb * workers_per_gpu`，
失败码为 `gpu_not_visible`、`gpu_not_found`、`insufficient_gpu_memory`、
`gpu_detection_failed`。`workers_per_gpu` 默认 1、最大 2；多卡只并行窗口。

### 统一 YAML 配置（推荐）

`pipelines/video2data/configs/base.yaml` 是基础配置；
`pipelines/video2data/configs/example.yaml` 通过 `extends: base.yaml` 覆盖机器相关
字段，可直接作为 `--config` 使用。`--config-overlay` 可重复，按出现顺序叠加：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --config pipelines/video2data/configs/base.yaml \
  --video /absolute/one_clip.mp4

PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --config pipelines/video2data/configs/example.yaml \
  --video /absolute/one_clip.mp4
```

- 合并规则：map 深 merge，list 和 scalar 整体替换；`null` 只是替换值，不删除键。
- `extends:` 路径相对声明它的文件解析，支持多层继承；循环报
  `config_extends_cycle`，父文件缺失报 `config_not_found`；overlay 写 `extends`
  报 `config_extends_not_allowed_in_overlay`。
- 每一层的相对路径先按该层文件所在目录解析为绝对路径，再参与合并；`~` 不展开。
- `schema_version` 和 `profile` 是身份字段，只能在 base 中定义；overlay 重复相同
  值会被剥离，改值报 `overlay_identity_mutation`。
- 顶层 `contract` 已移除，出现时报 `training_contract_removed`。
- `export.data_format` 可省略，唯一支持值是 `sequence-v1`；其它值（含
  `phase1-v1`）报 `unsupported_data_format`。`export.history_seconds`、
  `export.history_min_points`、`export.pts_tolerance_seconds`、
  `export.frame_offsets_seconds` 已移除，出现时报
  `training_export_options_removed`。`existing_splits` 沿用 `assign_source_splits`
  的冻结 split 映射。
- 命令行 `--video` / `--input-dir` / `--work-root` / `--output-root` 在 merge 之后
  覆盖配置文件。
- 解析结果写入 `<work_root>/run_config.resolved.json`，源文件路径与 SHA-256 写入
  `<work_root>/run_config.sources.json`；这两个是运行证据，不要手工修改。
- `work_root` 与 `output_root` 必须互不包含，输入不能位于 `work_root` 内。
- 旧 `--runtime-config` + `--export-config` JSON 入口继续兼容，但不能与
  `--config` 混用。纯导出 JSON 同样经过单格式校验，不能绕过。

### 纯导出已有运行

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id RUN_ID \
  --run-config pipelines/video2data/configs/base.yaml
```

纯导出只读取已有 run 的 `results.json`、`state.json`、阶段回执、冻结 publication
和 review 资源，不调用 `Workflow.execute()`，不产生新的 ViPE/Qwen 调用。
`data_format: sequence-v1` 或省略时只写序列包；旧的 phase1 配置在读取 run 之前
即被拒绝。同 run、同策略、同规则版本重复导出复用同一 `dataset_<id>`；规则版本
变化产生新包，旧包及人工意见保持不变。

旧 JSON 入口（继续兼容）：

```bash
# 运行 managed 批次（GPU/模型环境）
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --runtime-config /absolute/runtime.local.json \
  --input-dir /absolute/input --work-root /absolute/processing \
  --output-profile zero-foundry \
  --export-config /absolute/sequence_policy.json \
  --output-root /absolute/output

# 纯导出已有运行
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id RUN_ID \
  --output-root /absolute/output --config /absolute/sequence_policy.json
```

`sequence_policy.json` 形如 `{"export_color": false}`；可显式写
`"data_format": "sequence-v1"`，不能写 `phase1-v1`。

### 独立校验与退出码

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  verify --dataset-dir /absolute/output/dataset_<id>
```

- `0`：处理完整且至少一个有效 sequence。
- `1`：零有效 sequence 或处理未完整；仍写出可用诊断包。
- `2`：输入/合同/校验错误。
- 旧 phase1 根 schema：`passed=false`、退出码 2、原因
  `unsupported_dataset_format`，不尝试打开 training 数组。
- 未知根 schema：`unknown_manifest_schema`。

根清单分别记录：

- `artifact_complete`：文件写入与独立校验完成。
- `processing_complete`：本次必要阶段完整。
- `sequence_available`：至少一个有效 sequence。

三者不能互相替代；`training_eligible` 始终为 false。

## 7. 兼容与限制

- 新 profile 要求 `vipe.artifact_mode=depth_pose`、ViPE 后端、scene/hybrid 切分、
  `gpu_enabled=true`，并提供能 import 官方 ViPE/OpenEXR 的 `vipe.python`；缺项在
  preflight 报错。pose-only 旧缓存不能凭空补出深度。
- 当前 ViPE adapter 对整窗 dense 预测失败按整窗拒绝；`split_sequence_clips` 的
  `failure_ranges` 只增加两端切界，已知不会排除区间内部，也不从整窗失败中恢复
  子范围。该既有局限留待独立修复。
- geometry 检查复用 `geometry_quality` 的数值/域检查和 jump 证据；当前快照关闭
  较慢的 epipolar 视频证据，无法校准的域记 `needs_review`。
- `export_color` 默认关闭；开启会改变 dataset 身份并生成新版本，sequence 身份
  不变。颜色解码核对源视频 SHA-256 与源 PTS，不按 FPS 猜测。
- 复核服务首次读取时校验根清单、index 和序列文件哈希；之后按文件大小/mtime/inode
  缓存，文件变化会重新校验并拒绝。运行期追加意见不触发重哈希。
- 旧 phase1 训练配置与包停止支持；已有 sequence-v1 包继续可读；历史包不自动
  迁移、不原地改写。需要旧训练包时使用旧代码快照。
- 只有旧归一化深度时无法恢复超过 20 米的值或导出前分辨率，不声称可逆。
- 没有 GPU/模型时只能用 fixture 验证合同和文件流，不能当作真实全链路通过。
- 不自动删除旧 run、cache 或 review 目录，也不解决整个工作目录的存储去重。
