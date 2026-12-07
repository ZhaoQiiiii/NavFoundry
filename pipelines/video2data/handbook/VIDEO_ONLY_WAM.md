# 仅视频输入与 WAM / 导航目标 VLA 派生

本文只描述视频算法接入、派生候选和训练发布。调度、存储、数据库、Web 与部署方式沿用现有架构，不新增服务。

## 范围与限制

- 输入是一个本地 MP4 绝对路径和现有 runtime 配置模板。首版只接受当前 FFmpeg/ffprobe 能解码的 MP4；其他容器明确拒绝，不能只改后缀。
- 继续使用现有 10 阶段 `web_video_to_dataset` 主线。派生处理不新增第 11 个阶段，不放宽旧 `full_plan_complete` 的含义，也不改变复核包 `training_eligible=false`。
- 相机运动是估计值，不是机体状态或飞控动作。WAM 标签是原生尺度代理标签；VLA 输出相机坐标导航目标点，不预测飞控动作。
- 不生成成功、无碰撞或 planner 可达性标签；缺少证据时 `task_success` / `reachability` 为 `unknown`。
- 首版不下载模型、不安装环境。ViPE / Pi3 / Pi3X 的权重和运行环境按现有部署配置准备；模型不可用时只完成数值、索引和文件合同。

## 1. 仅视频输入

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/prepare_video.py \
  --video /absolute/path/input.mp4 \
  --template pipelines/video2data/configs/base.yaml \
  --work-root /absolute/path/video-run \
  --source-kind real \
  --reference "可选参考文本"
```

- `--source-kind` 取 `real` / `generated` / `unknown`，默认 `unknown`；不能把真实视频自动标成 generated。
- `--reference` 只写入 `instruction`。没有参考文本时不比较参考指令，VLM 仍保存独立观察；场景 Caption 不会被当成导航指令。
- 校验 MP4 容器、源文件哈希和路径边界；源文件只读，输入位于处理输出目录内会被拒绝。
- 输出 `<work-root>/input_config.json`；相同内容重跑复用，不同内容拒绝覆盖。

随后复用现有入口：

```bash
bash pipelines/video2data/scripts/pipeline/run_stage.sh init --config /absolute/path/video-run/input_config.json
bash pipelines/video2data/scripts/pipeline/run_stage.sh step --config /absolute/path/video-run/input_config.json \
  --run-id <RUN_ID> --stage register
# 单步阶段：register / quality / duplicates / analysis / source_pose / vipe /
#           qwen / semantic_gate / segments / publish
bash pipelines/video2data/scripts/pipeline/run_stage.sh run --config /absolute/path/video-run/input_config.json
```

`trajectory`、`annotation`、`segmentation` 是 `vipe`、`qwen`、`segments` 的友好别名；实际模型以配置和运行记录为准。phase 10 在 `<root>/published/review_<摘要>/` 冻结复核包；父样本 `human_review_status` 只表示既有复核结论。

## 2. 派生配置

```json
{
  "schema_version": "wam-derived-config-v1",
  "profiles": ["video_pretrain", "wam_camera_motion_native_v1", "vla_goal3d_native_v1"],
  "policy": {
    "geometry": {},
    "wam": {"history_frames": 4, "future_frames": 8},
    "goal": {},
    "scale": {
      "verified": false,
      "factor": null,
      "unit": "m",
      "scale_domain_id": null,
      "source": "待填写可追溯尺度证据"
    },
    "body_extrinsics": {
      "T_body_camera": null,
      "units": "m",
      "verified": false,
      "source": "待填写可追溯外参证据"
    },
    "eligibility": {
      "accept_native_scale_proxy": true,
      "accepted_scale_domains": ["all"],
      "training_eligibility": {"verified": false, "source": "待填写可追溯依据"},
      "target_coordinate_frame": "camera"
    }
  },
  "sample_groups": [{"group_id": "source_or_duplicate_group", "sample_ids": ["sample_1"]}],
  "split_seed": 0,
  "annotation": {
    "model": {
      "mode": "shared",
      "endpoint": "https://example/v1/chat/completions",
      "model": "model-name",
      "revision": "pinned-revision",
      "api_key_env": "MODEL_API_KEY"
    }
  }
}
```

- `accepted_scale_domains: ["all"]` 会展开为本次几何计算出的尺度域；消费者仍须显式设置 `accept_native_scale_proxy=true`。
- `training_eligibility.verified` 只有存在可追溯依据时才设为 `true`；否则所有严格准入保持 false，只生成候选。
- `scale` 同时用于目标换算和准入证据；必须写明确的 `scale_domain_id`（可在首次 build 的 `geometry_checks.json` 中查看）且 `unit` 为 `m`，否则只记录缺项，不生成米制目标。`eligibility.metric_scale` 是同一对象的兼容别名，两者不一致会报 `scale_evidence_conflict`。
- `body_extrinsics` 需包含 `T_body_camera`、`units: "m"`、`verified`、`source`；缺失或未验证时不会用单位阵替代。
- 派生复核始终必需，不能通过配置关闭；`require_review` 不是受支持的开关。
- `sample_groups` 可写 `source_sha256`；未提供时按源视频哈希并组，并合并父包 `duplicates.json` 的重复对。`metadata.json.group_splits` 记录实际分组与 split，便于新样本复用。
- annotate/export 必须使用与 build 相同的冻结配置；改 profiles、policy、尺度或外参证据后需要重新 build 一个新的派生版本，旧审核不会沿用。
- `annotation.model` 只用于 annotate；冻结配置只保存凭据环境变量名，不保存凭据内容。

## 3. 派生命令

构建候选：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/build_wam_dataset.py \
  --review-dir <root>/published/review_<摘要> \
  --config /absolute/path/derivation.json \
  --output-root /absolute/path/derived-root \
  --action build
```

输出 `<output-root>/derived/wam/<derivation_id>/`，含 `identity.json`、`config.json`、`geometry_checks.json`、`motion_labels.npz`、`goal_labels.npz`、`tasks.jsonl`、`windows.jsonl`、`eligibility.json`、`report.json`、`manifest.json`。候选构建完成时 `training_release_created=false`，不会自动发布训练集。

生成回顾性指令：

```bash
pipelines/video2data/scripts/pipeline/build_wam_dataset.py ... --action annotate --derivation-id <base_id>
```

- 标注回执写入新派生版本的 `annotations/`；重复运行复用已成功回执，不重复调用模型。
- 生成指令标记 `instruction_origin=hindsight_generated`、`review_status=pending`，不自动获得准入。

候选导出报告（不创建训练发布）：

```bash
pipelines/video2data/scripts/pipeline/build_wam_dataset.py ... --action export --derivation-id <id>
```

严格导出：

```bash
pipelines/video2data/scripts/pipeline/build_wam_dataset.py ... --action export --derivation-id <id> \
  --reviews /absolute/path/reviews.json --require-eligible
```

- 审核文件可以是数组或 `{"reviews": [...]}`；每条包含 `profile`、`decision`（`keep` / `reject` / `pending`）、`candidate_digest`、`reviewer`，以及 `window_id` 或 `task_id`。
- 审核必须绑定当前候选摘要。摘要不符时返回 `review_binding_expired`，不能沿用旧审核。
- 父样本 `keep` 不能替代派生审核；父样本 `reject` 不会被派生审核覆盖。
- 每个所选 profile 独立验收；任一所选 profile 零合格样本时命令返回非零并报告 `failed_profiles`。全部所选 profile 零合格时不创建空训练集。

annotate 和 export 必须显式传 `--derivation-id`，不使用 latest 指针。

### 标准候选包（推荐）

派生完成后，推荐用统一导出层生成 WAM/VLA 共享候选包：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --runtime-config /absolute/path/video-run/input_config.json \
  --derivation-config /absolute/path/derivation.json \
  --output-root /absolute/path/candidate-root
```

只整理已有冻结结果、不重跑模型时：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_dataset_bundle.py export \
  --review-dir <root>/published/review_<摘要> \
  --derived-dir <root>/derived/wam/<derivation_id> \
  --output-root /absolute/path/candidate-root
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/export_dataset_bundle.py verify \
  --bundle-dir <output-root>/candidate_bundles/<bundle_id>
```

候选包写入 `<output-root>/candidate_bundles/<bundle_id>/`，包级
`training_eligible=false`、`training_release_created=false`；它不是训练发布，旧的
`build_wam_dataset.py --action export --require-eligible` 仍是严格训练发布路径。格式、
字段、复制/生成哈希语义和只读 reader 见 [DATASET_BUNDLE.md](DATASET_BUNDLE.md)。

## 4. 结果与加载

```text
<output-root>/derived/wam/<derivation_id>/
  identity.json           # 父版本、代码/配置/标注摘要
  config.json             # 冻结派生配置
  geometry_checks.json    # 几何域、有效区间、检查结果
  motion_labels.npz       # 相对运动标签与掩码
  goal_labels.npz         # 三维目标及坐标/尺度引用
  tasks.jsonl             # 任务终点、指令和证据
  annotations/            # 指令生成回执（仅 annotate）
  windows.jsonl           # 对齐窗口、内联文本及视频引用
  eligibility.json        # 各 profile 的候选/准入/原因
  report.json             # 覆盖率、跳过原因、运行成本、HDF5 对照
  manifest.json           # 完整文件清单

<output-root>/training_releases/<release_id>/
  videos/                 # 只复制入选片段
  windows.jsonl           # 发布目录内相对路径
  motion_labels.npz
  goal_labels.npz
  tasks.jsonl
  metadata.json           # schema、坐标、尺度域、split、统计量
  manifest.json           # 完成标记与文件摘要
```

```python
from video2data.tasks.conversion.dataset_export.wam_dataset import (
    load_wam_window,
    load_navigation_sample,
)
window = load_wam_window("<release_dir>", "<window_id>")
sample = load_navigation_sample("<release_dir>", "<sample_id>")
```

VLA 的同一任务可以包含多个观测锚点。训练时遍历
`sample["tasks"][i]["observations"]`，每项的 `history_frames`、
`history_frame_indices` 和 `goal` 一一对应，历史最后一帧即目标坐标的锚点。
任务级 `history_frames` 与 `goal` 仅保留首个有效观测的兼容视图，不能与全部目标交叉配对。
超出任务范围或找不到对应片段的目标不会进入训练发布。

导航指令调用只在服务明确支持时发送关闭 thinking 的参数；有指令却标记
`no_visible_goal` / `insufficient_evidence` 的响应作为失败保留，不转成有效指令。
`annotate` 返回 `failed_tasks`；任一模型子任务失败时 `ok=false`、CLI 返回非零。

加载器校验发布 manifest 的文件摘要和每个 clip PTS，按记录中的 `local_frame_index` 解码；源帧身份保留在记录里。移动发布目录、隐藏原工作目录后仍可独立加载。历史帧是训练输入，未来帧只作目标/证据；回顾性指令可用离线证据生成，但不能伪装成在线可见信息。回顾性指令可以定义训练任务，但评估必须使用独立任务指令，不能据此宣称在线导航泛化。

候选包使用另一套只读接口：

```python
from video2data.tasks.conversion.dataset_export.candidate_reader import (
    load_candidate_task,
    load_candidate_window,
)
```

返回结果标记 `bundle_kind=candidate`、`training_eligible=false`，仅供检查/预览；读取前会
独立验包，不替代训练准入，也不会被旧训练 loader 当作正式发布。

## 5. 字段与准入

| profile | 含义 | 严格准入额外条件 |
| --- | --- | --- |
| `video_pretrain` | 视频预训练 | 父样本 `keep`、来源/画面/连续性；不依赖几何或描述 |
| `wam_camera_motion_native_v1` | 原生尺度相机相对运动 WAM | 几何/窗口通过、显式接受原生尺度域、派生复核 `keep`、训练资格已核验 |
| `vla_goal3d_native_v1` | 相机坐标原生尺度最终目标点 | 目标有效、指令已审核、原生尺度接受、派生复核 `keep`、训练资格已核验 |
| `vla_goal3d_metric_v1` | 米制/机体目标点 | 上述条件 + 同域米制尺度证据 + 目标坐标系声明 +（机体）已验证米制外参 |
| `vla_control` | 飞控动作 | 始终 `unsupported_missing_control_contract` |

- `coordinate_frame_id`：独立轨迹域。不同分析窗口的 ViPE 估计不合并；同一来源轨迹域可在多个分析窗口内使用。
- `scale_status` / `scale_domain_id`：原生尺度与米制严格隔离，不能只改字段名。
- `valid` / `mask` / `reason`：缺失或不合格标签用掩码和原因表示，不填零冒充真实动作。
- `delta_t`：端点实际 PTS 差；稀疏位姿不插值、不外推。
- `goal_origin=hindsight_terminal`：回顾性终点，不代表完整视频的真实任务终点，也不产生任务成功标签。
- split 先按原始视频/已知重复组分配；同组不跨 train/validation/test；小数据集允许空 split 并显式报告；标准化统计只使用 train。

## 6. 失败与恢复

- 父包 manifest 摘要不符：停止，不读取半截数据。
- 已冻结的派生/发布版本先校验并复用，不覆盖；中断的 staging 不会被当成有效版本。
- 标注先落盘成功回执；失败重试可继续，任务内容变化后旧回执返回 `annotation_receipt_does_not_match_task`。
- 输出根不能覆盖父复核包；源、派生和训练输出使用独立目录。
- annotate/export 不使用 latest 指针；必须显式选择派生版本。

## 7. 未验证项

本机 ViPE 可执行文件和权重清单不可用，因此没有真实轨迹模型基线；几何精度、证据充分性、人工标注通过率、ATE/RPE、planner 实机效果和训练收益均未评估。Task 6 的评测记录位于忽略目录 `datasets/validation-20261202/benchmark/task6_evaluation.json`。这些状态不能合并成笼统的“已通过”。
