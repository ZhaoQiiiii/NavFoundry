# 训练 / 报告 / 复核文件管理（managed dataset v1）

本文描述 `zerofoundry-managed-dataset-v1` 批次包。它把一个批次的训练片段、阶段报告和人工复核资源交付为三个并列目录：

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
| dataset id | 批次身份、输入/回执、模型与代码、导出策略（含 color 开关）及失败状态的摘要 |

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
from drone_pipeline.tasks.conversion.dataset_export.phase1_dataset import load_phase1_batch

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
- 证据按 `(video_id, range_id, filename)` 去重；被拒绝且没有训练 clip 的范围仍可有 `reports/evidence/video_<id>/<range_id>/`。
- 报告不复制完整 artifacts、runtime 或 code bundle；模型配置去凭据；JSON 不允许 NaN。

## 5. 复核服务

```bash
PYTHONPATH=runtime:. .venv/bin/python scripts/review/serve_dataset.py \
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

managed batch 的 runtime 配置需提供 `vipe.executable` 和 `vipe.python`（后者是能 import 官方 ViPE/OpenEXR 的解释器），并设置 `vipe.artifact_mode=depth_pose`。

```bash
# 运行 managed 批次（GPU/模型环境）
PYTHONPATH=runtime:. .venv/bin/python scripts/pipeline/run_video_dataset.py \
  --runtime-config /absolute/runtime.local.json \
  --input-dir /absolute/input --work-root /absolute/processing \
  --output-profile zerofoundry-managed-dataset-v1 \
  --export-config /absolute/managed_dataset.json \
  --output-root /absolute/output

# 纯导出已有运行
PYTHONPATH=runtime:. .venv/bin/python scripts/pipeline/export_managed_dataset.py \
  export --processing-root /absolute/processing --run-id RUN_ID \
  --output-root /absolute/output --config /absolute/managed_dataset.json

# 独立校验
PYTHONPATH=runtime:. .venv/bin/python scripts/pipeline/export_managed_dataset.py \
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
