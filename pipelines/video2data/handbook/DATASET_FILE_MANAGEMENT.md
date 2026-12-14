# 训练 / 报告 / 复核文件管理（managed dataset v1）

本文描述 `zero-foundry` 批次包（旧标识 `zerofoundry-managed-dataset-v1` 仍可读取）。它把一个批次的训练片段、阶段报告和人工复核资源交付为三个并列目录：

```text
dataset_<id>/
├── manifest.json
├── training/
├── reports/
└── review/
```

该包仍不是正式训练发布：根清单和训练清单都记录 `training_eligible=false`。旧候选包（`zerofoundry-candidate-bundle-v1`）继续按原格式读取，不在原地转换。

## 1. 目录

```text
dataset_<id>/
├── manifest.json
├── training/
│   ├── dataset.json
│   └── clips/
│       └── video_<source_sha256>/
│           └── clip_<id>/
│               ├── depth.npy
│               ├── samples.npz
│               ├── trajectory.npz
│               └── color.npy            # 可选，默认关闭
├── reports/
│   ├── summary.json
│   ├── stages/
│   │   ├── register.json  quality.json  duplicates.json  analysis.json
│   │   ├── source_pose.json  vipe.json  qwen.json  semantic_gate.json
│   │   ├── segments.json  publish.json
│   │   └── geometry.json  sampling.json
│   └── evidence/video_<id>/<range_id>/
│       ├── preview.mp4
│       └── ...                          # 证据帧、范围映射等
└── review/
    ├── index.html
    ├── assets/dataset_review.{js,css}
    └── decisions.jsonl                  # 可变追加记录，初始为空
```

`video_<id>` 是原始视频身份；`clip_<id>` 是同一镜头、同一分析/轨迹坐标域内的连续可用范围，不是一个训练 sample。单个视频可有多个 clip；缺帧、时间断点或模型失败会在域内继续拆分，轨迹与窗口不跨域拼接。

## 2. 身份规则

| 身份 | 规则 |
| --- | --- |
| video id | 原始视频完整 SHA-256；相同内容只保存一组数组，所有路径别名进入 sources 表 |
| clip id | `clip_` + 源身份、源帧半开范围、analysis window、坐标域与派生策略的摘要；color 开关不参与 |
| sample id | `sample_` + clip id 与九个源帧索引的摘要 |
| dataset id | 批次身份、输入/回执、模型与代码、导出策略（含 color 开关）、导出规则版本及失败状态的摘要 |

训练 split 按源视频/已知重复组分配；同一源视频的 clip 不会跨 `train`、`validation`、`test`。人工复核意见不参与 clip 或 dataset 身份。

## 3. 训练文件

| 文件 | 合同 |
| --- | --- |
| `depth.npy` | float32 `[T,96,160]`；米制深度按 `clip(depth/20,0,1)`，无效值为 NaN；每帧只保存一次 |
| `samples.npz` | `sample_ids[N]` 定长 Unicode；int64 `frame_indices[N,9]`；float64 `timestamps[N,9]`；float32 `state_goal[N,25]` |
| `trajectory.npz` | float32 `camera_to_world[T,4,4]`；float64 `timestamps[T]`；int64 `source_frame_indices[T]`；有内参时 float32 `intrinsics[T,3,3]` |
| `color.npy` | 可选 uint8 `[T,96,160,3]` RGB；与 depth 使用相同源帧和行号；面积缩小到 160×96 |

State–Goal 保持 25 维：`p0(3), v0(3), a0(3), j0(3), q_wxyz(4), pg(3), vg(3), ag(3)`。九帧每隔 0.2 秒覆盖 1.6 秒；当前状态只用过去 0.5 秒轨迹拟合；位置和导数表达在当前 OpenCV 相机坐标系。`state_kind=camera_proxy`、`goal_kind=hindsight_terminal`，不是真实飞控状态或任务目标。

训练读取只依赖 `training/`：

```python
from video2data.tasks.conversion.dataset_export.phase1_dataset import load_phase1_batch

batch = load_phase1_batch("/path/dataset_x/training", clip_id, [0, 1],
                          include_color=False)
batch["depth"]       # [B,9,1,96,160]
batch["state_goal"]  # [B,25]
```

复制 `training/` 到新位置后仍可读取；`reports/` 和 `review/` 不是读取训练数组的前提。

## 4. 报告与证据

`reports/summary.json` 覆盖所有输入，包括 rejected、failed 和 blocked。未知指标写 `null` 并说明原因，不按 0 处理。`reports/stages/*.json` 记录执行状态、阈值、指标、失败原因和证据引用；未执行的阶段明确写 `not_executed`，不会因为文件存在就声明成功。

- `geometry.json` 和 `sampling.json` 是末端派生报告，不属于 `VIDEO_ORDER`。
- 预览优先复用既有 segments MP4；训练 clip 是预览子范围时，在证据目录写 `range_mapping_<clip_id>.json`。
- 证据按 `(video_id, range_id, filename)` 去重；同一键只有字节哈希一致时才复用，内容不同仍报 `evidence_conflict`。边界证据使用源图各自的 basename，不按场景帧号重命名。被拒绝且没有训练 clip 的范围仍可有 `reports/evidence/video_<id>/<range_id>/`。
- 输入 `reasons` 只列非空的异常类别；`metrics.anomalies` 中的空列表仍原样保留，便于区分“未检测到”和“未执行”。
- 不足 2 帧的分析窗口在物化阶段跳过，写入 `segments.skipped_ranges`（含 `analysis_window_id`、范围与 `reason=too_short`）；managed 导出同样跳过其活动 preview 和训练候选，并在 `summary.segment_rejections` 记录原范围。
- flicker 有效视图由 analysis 依据已检测硬切（`content`/`adaptive`）和时间断点派生：原始 `anomalies` 保留为 `raw_anomalies`，有效 `anomalies`/`status` 连同 `quality_refinement.excluded_transition_frames` 在 summary 与 review 的 `quality_info` 中展示。只抑制边界帧自身的单次亮度比较，不扩大到边界邻域；只有 `fade` 的候选不做硬切抑制。
- 切片记录的 `start_pts`/`end_pts` 是首末源帧 PTS；两者差值不是媒体时长，单帧片段该差值为 0。覆盖验收要求物化范围与显式跳过范围恰好覆盖源帧且互不重叠。
- 报告不复制完整 artifacts、runtime 或 code bundle；模型配置去凭据；JSON 不允许 NaN。

## 5. 复核服务

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/review/serve_dataset.py \
  --dataset-dir /absolute/output/dataset_<id> --port 18140
```

服务只绑定 `127.0.0.1`，页面 `/review/index.html` 与资源均从包内读取。主要路由：

| 路由 | 用途 |
| --- | --- |
| `/api/dataset` | 清单、training 索引、summary 与已追加意见 |
| `/api/reports?stage=...` | 单个阶段报告 |
| `/api/sample?clip_id=...&sample_id=...` | 九帧索引、时间戳与 State–Goal |
| `/api/frame?clip_id=...&index=...&kind=depth|color` | 按需生成 PNG，不落盘 |
| `/api/trajectory?clip_id=...` | 轨迹 JSON |
| `/media?path=...` | 清单内证据/静态文件，支持 Range |
| GET/POST `/api/decisions` | 读取/追加人工意见 |

人工意见只追加到 `review/decisions.jsonl`，使用运行期锁和幂等 `request_id`；不修改冻结报告、数组或准入状态。意见包含 dataset/manifest 身份、clip/sample 或报告范围 ID、复核人、时间、决定和备注。`keep` 不自动授权训练。

## 6. 命令与退出码

managed batch 的 runtime 配置需提供 `vipe.executable` 和 `vipe.python`（后者是能 import 官方 ViPE/OpenEXR 的解释器），并设置 `vipe.artifact_mode=depth_pose`。managed 示例：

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

说明：`inference_long_edge` 只影响 ViPE 临时输入，最终深度仍下采样到 `[T,96,160]`；managed 批次缺省 **512**，显式 `0` 关闭，legacy 直接调用未设置时仍为 0；640 可作为质量优先的备选。`gpus` 必须显式列出要使用的物理 GPU（如 `[0, 1]`），不再支持 `"auto"`；旧 `vipe.gpu: N` 仍可用，但不能与 `gpus` 同时设置，两者都未设置时默认 `[0]`。`min_free_memory_mb` 是每个 worker 需要的最小空闲显存（MiB），默认 **4096**，显式 `0` 关闭检查；上面的 **20480** 按 2a100 站点（2×A100-PCIE-40GB）设置。启动任何 ViPE 窗口前会先通过 `nvidia-smi` 检查每个指定 GPU，要求 `free_mb >= min_free_memory_mb * workers_per_gpu`；不满足时直接失败，不跳过 GPU，也不降低 worker 数。失败码：GPU 不在 `CUDA_VISIBLE_DEVICES` 中为 `gpu_not_visible`，`nvidia-smi` 列表中不存在为 `gpu_not_found`，空闲显存不足为 `insufficient_gpu_memory`，`nvidia-smi` 失败或超时为 `gpu_detection_failed`。检查通过后，空闲显存快照记录在 `vipe_pose` 结果的 `gpu_memory`（`{gpu_id: {"total_mb": ..., "free_mb": ...}}`；关闭检查时为 `{}`）。`workers_per_gpu` 默认 1、最大 2；多卡只并行窗口，不合并不同窗口的坐标系。

### 统一 YAML 配置（推荐）

`pipelines/video2data/configs/base.yaml` 是基础配置，保存全部默认值；`pipelines/video2data/configs/example.yaml` 通过 `extends: base.yaml` 只覆盖机器相关字段，可直接作为 `--config` 使用。下面的命令直接使用仓库内的文件（在仓库根目录执行），用 `--config` 指定基础配置或 extends 后的完整配置；如需额外覆盖，可重复 `--config-overlay` 按出现顺序叠加：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --config pipelines/video2data/configs/base.yaml \
  --video /absolute/one_clip.mp4

# 或者直接使用 extends 示例，不需要额外 overlay
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --config pipelines/video2data/configs/example.yaml \
  --video /absolute/one_clip.mp4
```

- 合并（merge）规则：map 深 merge，list 和 scalar 整体替换；没有用 `null` 删除键的语义，写 `null` 只是把该键替换为 null。
- `extends:` 写在配置顶部，路径相对声明它的文件解析，支持多层继承；循环报 `config_extends_cycle`，父文件缺失报 `config_not_found`。`--config-overlay` 只接受普通覆盖层，不能在 overlay 里写 `extends`（报 `config_extends_not_allowed_in_overlay`）。
- 每一层的相对路径先按该层文件所在目录解析为绝对路径，再参与合并；最终 resolved 中路径均为绝对路径。`~` 不展开。
- `schema_version` 和 `profile` 是身份字段，只能在 base 中定义；overlay 重复相同值会被剥离，改值报 `overlay_identity_mutation`。`contract` 是固定合同，只读，必须与冻结值完全一致，否则报 `fixed_contract_not_configurable`。
- 命令行 `--video` / `--input-dir` / `--work-root` / `--output-root` 在 merge 之后覆盖配置文件。
- 解析结果写入 `<work_root>/run_config.resolved.json`；`--config`、所有 `extends` 父文件和每个 `--config-overlay` 的路径和 SHA-256 写入 `<work_root>/run_config.sources.json`。这两个文件是运行证据，不要手工修改。
- `work_root` 与 `output_root` 必须互不包含，输入不能位于 `work_root` 内。
- 旧 `--runtime-config` + `--export-config` JSON 入口继续兼容，但不能与 `--config` 混用。
- YAML 类型陷阱：YAML 1.1 会把裸写的 `yes` / `on` / `no` / `off` 解析为布尔值，需要字符串时加引号（如 `"yes"`）；版本号、纯数字 commit、`0.10` 这类以数字开头的字符串值也建议加引号。
- 密钥只写环境变量名（如 `api_key_env: QWEN_API_KEY`），不要写明文凭据；嵌入凭据会被拒绝。

纯导出已有运行（`--run-config` 同样支持重复 `--config-overlay`；省略 `--output-root` 时使用配置中的 `output_root`）：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id RUN_ID \
  --run-config pipelines/video2data/configs/base.yaml
```

纯导出只读取已有 run 的 `results.json`、`state.json`、阶段回执、冻结 publication 和 review 资源，不调用 `Workflow.execute()`，不产生新的 ViPE/Qwen 调用。导出规则版本写入根清单 `batch.export_rules_version` 并参与 dataset id：同 run、同导出策略、同规则版本重复导出复用同一 `dataset_<id>`；只升级规则版本会产生新包，旧包及其中的人工意见保持不变。

旧 JSON 入口（继续兼容）：

```bash
# 运行 managed 批次（GPU/模型环境）
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --runtime-config /absolute/runtime.local.json \
  --input-dir /absolute/input --work-root /absolute/processing \
  --output-profile zero-foundry \
  --export-config /absolute/managed_dataset.json \
  --output-root /absolute/output

# 纯导出已有运行
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id RUN_ID \
  --output-root /absolute/output --config /absolute/managed_dataset.json
```

独立校验：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_managed_dataset.py \
  verify --dataset-dir /absolute/output/dataset_<id>
```

- `0`：正常完成且存在候选窗口。
- `1`：零窗口或处理未完整；仍写出可用的诊断报告。
- `2`：输入/合同/校验错误。

根清单分别记录：

- `artifact_complete`：文件写入和校验完成。
- `processing_complete`：本次必要阶段完整。
- `training_candidate_available`：存在至少一个训练窗口。

三者不能互相替代。`training_eligible` 始终为 false。

## 7. 兼容与限制

- 新 profile 要求 `vipe.artifact_mode=depth_pose`、ViPE 后端、scene/hybrid 切分、`gpu_enabled=true`，并提供能 import 官方 ViPE/OpenEXR 的 `vipe.python`；缺项在 preflight 报错。pose-only 旧缓存不能凭空补出深度。
- 当前 ViPE adapter 对整窗 dense 预测失败按整窗拒绝，并从报告的范围拒绝记录中体现；`split_phase1_clips` 的 `failure_ranges` 拆分是给未来逐帧 failure mask adapter 的合同，不会从整窗失败中恢复子范围。
- geometry 检查复用 `geometry_quality` 的数值/域检查和 jump 证据；当前 managed 快照关闭较慢的 epipolar 视频证据，无法校准的域记 `needs_review`，严重域拒绝会阻止该窗口导出。
- `color` 默认关闭；开启会改变 dataset 身份并生成新版本，训练 clip 身份保持不变。颜色解码核对源视频 SHA-256 与源 PTS，不按 FPS 猜测。
- 复核服务首次读取时校验根清单和训练清单的文件哈希；之后按文件大小/mtime/inode 缓存，文件变化会重新校验并拒绝。运行期追加意见不触发重哈希。
- 没有 GPU/模型时只能用 fixture 验证合同和文件流，不能当作真实全链路通过。
- 不自动删除旧 run、cache 或 review 目录，也不解决整个工作目录的存储去重。

## 8. sequence-v1 可选导出

`export.data_format: sequence-v1`（`pipelines/video2data/configs/example.yaml` 有
生效示例）把批次导出为 `dataset_<id>/{manifest.json,sequences,reports,review}`：

- `sequences/dataset.json` 是序列索引；每条序列在
  `sequences/video_<sha>/clip_<id>/` 下存放 `depth.npy`（float32 米）、
  `trajectory.npz`（float64 p/q、source_frame_indices、可选 intrinsics）、
  `timestamps.npy`（源 PTS）、`meta.json`、`record.json` 和可选 `rgb.npy`。
- 不生成 `samples.npz`、`state_goal`、`goal.json`；根清单没有 `training` 键，
  也不写 `training_candidate_available`。
- 根状态为 `artifact_complete`、`processing_complete`、`sequence_available`、
  `training_eligible=false`；零有效序列仍生成完整诊断包，`sequence_available=false`。
- 导出身份只含源 SHA-256、源帧半开范围、analysis window、坐标域与
  `sequence-export-v1` 规则；窗口参数不进入序列身份，color 只改变 dataset 身份。
- 旧预测没有 `image_geometry` receipt 时仍导出 depth/p/q，但原 K 只作为
  `native_intrinsics` 且 `unverified`；请求 RGB 会以
  `image_geometry_unverified` 失败，不猜测 crop/warp。
- 复核页面读取 `/api/dataset` 的统一 `data` 视图；sequence 模式隐藏 sample 选择
  与 State–Goal，`/api/sample` 返回 `409 sample_derivation_not_available`，意见仍可
  绑定 clip 或报告范围。
- 公共读取、纯导出/verify/review 命令、退出码和后续 ZeroWAM 边界见
  [统一序列数据格式](../../../docs/data_sequence_format.md) 与
  [ZeroWAM 序列接入交接](../../../docs/zerowam_sequence_handoff.md)。

`phase1-v1` 仍是缺省值；历史包不迁移、不原地改写，旧归一化深度不能反推完整值。
