# 视频数据清洗流程

视频主线固定为 10 个阶段，顺序由 [VIDEO_ORDER](../pipelines/video2data/tasks/registry.py) 定义，`Workflow.execute()`（[workflow.py](../pipelines/video2data/workflows/web_video_to_dataset/workflow.py)）按序执行。阶段执行成功、样本合格、发布物可训练是三件独立的事。

## 主流程

```text
原始 MP4
  ├─ prepare_video.py        单视频 → runtime config（可选）
  ├─ run_video_dataset.py    推荐端到端：run config → runtime → Workflow → managed export
  ├─ web_video_to_dataset    init / step / review / publish / verify 单步入口
  ├─ batch.py                多数据集批量入口，同一套 10 阶段各跑一遍
  └─ framework --workflow video_to_review  冻结 runtime 后转交同一 Workflow
        ↓
register → quality → duplicates → analysis → source_pose
→ vipe → qwen → semantic_gate → segments → publish
        ↓
verify + managed export
```

`run_video_dataset.py` 是推荐端到端入口，从统一 YAML 生成 runtime、运行 10 阶段并导出 managed 包；`prepare_video.py` 只生成输入配置；`batch.py` 按数据集复用同一套阶段；`framework` 只负责冻结和分发，`plan` 不写运行产物。

## 十个阶段

| 阶段 | 键 | 做什么 | 主要输出 | 相关配置 |
| --- | --- | --- | --- | --- |
| 1 登记 | `register` | 校验 MP4 和 sidecar 的 SHA-256，复制并记录来源 | 输入行、来源记录 | `run`；`sources.video.source_kind`（仅 `prepare_video.py`） |
| 2 画质 | `quality` | 解码、帧数/PTS，标记模糊、过暗、过曝、冻结、闪烁候选 | QC 指标 | `cleaning.quality` |
| 3 去重 | `duplicates` | SHA-256 精确重复、pHash 近重复 | 重复候选 | `cleaning.duplicates` |
| 4 分析范围 | `analysis` | 按镜头变化和时间边界划定范围，只写范围 | 分析窗口 | `cleaning.segmentation` |
| 5 源轨迹 | `source_pose` | SpatialVID 的 pose、内参、frame_index 对齐；其他来源记不适用 | 来源轨迹引用 | 无 |
| 6 轨迹估计 | `vipe` | ViPE、Pi3 或 Pi3X 估计相机运动；SpatialVID 保留源轨迹 | 估计轨迹 | `models.trajectory_backend`、`models.vipe`、`models.pi3` |
| 7 内容标注 | `qwen` | VLM 生成 Caption；可选 `visual_audit`、`physical_screening`；有参考指令时再比对 | 标注、原始响应、证据帧 | `models.qwen`、`run.annotation_workers` |
| 8 语义检查 | `semantic_gate` | 检查结论与证据是否一致，冲突或不足标待复核 | 筛查结果 | 无 |
| 9 切分 | `segments` | 按分析范围导出 MP4，附帧映射、标注和轨迹引用 | 复核片段 | `cleaning.segmentation` |
| 10 发布 | `publish` | 冻结复核包、补发血缘、自动验收 | publication、verification | `run.output_root`；managed 导出用 `export` |

`vipe`、`qwen` 是保留的历史阶段键，实际模型以配置和回执为准。`source_pose` 与 `vipe` 都属于对齐步骤，源轨迹导入失败不会自动触发补估。`segments` 产出片段不代表样本合格；`publish` 发布物也不自动获得训练准入。

## 主线以外

`init` 冻结配置、输入和代码身份并创建 Run；`review` / `publish` 记录人工复核并生成新发布版本；`verify` / `trace` 做发布后验收和来源回查；`replay-lineage` 只补发已落盘事件。

视频生成、专项筛查、ROS bag → BEV、background studio 是其他分支，不接入这 10 个阶段。`action_align`、`safety_event_annotate`、`event_clip` 仍标记为未实现。

## 配置与输入合同

用户只维护两个分层入口：[`base.yaml`](../pipelines/video2data/configs/base.yaml) 保存项目默认值，参照 [`example.yaml`](../pipelines/video2data/configs/example.yaml) 创建派生 YAML（`extends: base.yaml` 或指向实际 base 的路径），只写需要覆盖的字段。派生文件可以放在任意目录，此时 `extends` 改成实际 `base.yaml` 的路径。

- **合并与路径**：字典深合并；列表/标量整体替换；相对路径按声明它的 YAML 目录解析，endpoint、模型 ID、Prompt 不当路径。
- **identity 与合同**：`profile` 只能写在 base；旧 `schema_version` 和旧 profile 值仍可读，新配置不再要求 `schema_version`；`contract` 冻结值不可覆盖。
- **未选中的分支**：允许保留示例路径；加载不检查文件存在，选中分支在执行副作用前检查必填项和输入。

主流程实际读取的配置段：

| 配置段 | 用途 |
| --- | --- |
| `profile`、`contract` | identity、固定合同 |
| `run` | 路径、namespace、GPU、lineage、batch 和 worker 上限 |
| `cleaning` | phase 2/3/4/9 的画质、去重、分析和切分参数 |
| `models` | phase 6 的轨迹后端、ViPE/Pi3；phase 7 的 `qwen` |
| `export` | managed 包导出，不是 10 阶段本身 |
| `sources` | `prepare_video.py` 的 `source_kind` |
| `workflows.video_to_review` | framework 校验 `stages`；`runtime_overrides` 只被 `prepare_video`、`batch`、framework 使用，`run_video_dataset` 不继承 |
| `workflows.caption_multisource` | 仅 `batch.py` / `batch_report.py` 批量入口；已从 `base.yaml` 移除 |
| `tasks.*`、generated/ROS workflow、background studio | 不属于这 10 个阶段的主流程；已从 `base.yaml` 移除，需要时单独提供分支配置 |

输入记录至少包含 `sample_id`、`kind`、绝对 `path`、SHA-256、来源及授权说明。

- **generated**：生成意图保存在 `original_instruction`；有生成清单时通过 `upstream` 引用其路径、摘要、Run 和 Dataset ID。
- **spatialvid**：提供实际的 pose、intrinsics、frame_index 等 sidecar，按原始行索引适配，不外推缺失轨迹。
- **ROS**：沿用 `video2data.config.Config`，Topic、坐标单位和时间源必须实际检查。
- 新来源先写适配器和测试，不能只改 `kind`。凭据只放环境变量，业务路径和模型目录写在派生 YAML，不提交数据或凭据。

## 模型与服务

- **phase 6**：ViPE、Pi3、Pi3X 三选一，需要对应权重、版本记录和 GPU；SpatialVID 复用来源轨迹，不运行估计模型。
- **phase 7**：需要支持多帧图像输入的 VLM。`models.qwen.mode: local` 使用本地 Qwen；`shared` 接入兼容服务，可设置 `gpu_enabled: false`。可选开启 `visual_audit` 和 `physical_screening`。
- **其他阶段**：不新增模型推理；phase 10 的完整血缘验收需要 Marquez 可用，Marquez 不是模型服务。
- **CPU 模式**：未启用的模型步骤会记录 blocked 或 not applicable，不能算作完成全部 10 阶段。

## 仅视频输入与 sequence 数据集

单 MP4 使用统一 `--config` 入口：`run_video_dataset.py --config <yaml>` 执行 managed 主链路并直接导出 `dataset_<id>/video_<sha>/sequence_<id>/` 连续序列包，不再生成候选包、WAM/VLA 派生或旧 `published/<version>/` 发布物。已有 frozen run 可用 `export_managed_dataset.py export` 纯导出，或 `verify` 校验包；两者都不重跑模型。旧 `--runtime-config` / `--derivation-config` / `--export-config` / `--output-profile` 以及 `build_wam_dataset.py`、`export_dataset_bundle.py` 已下线；`video_curation` 的 sample-level 发布仍保留。包级 `training_eligible=false`，不是训练准入或正式训练发布。详见 [DATASET_FILE_MANAGEMENT.md](../pipelines/video2data/handbook/DATASET_FILE_MANAGEMENT.md)。

## 验证范围

当前 CPU 冒烟验证使用 23 帧合成视频，实跑 phase 1–4，并检查产物与页面读取；不代表轨迹估计、VLM、完整发布或真实数据筛查准确率已通过。

- [视频主线单步操作](../pipelines/video2data/handbook/MANUAL_STAGES.md)
- [轨迹模型配置](../pipelines/video2data/configs/base.yaml)
- [阶段注册与执行顺序](../pipelines/video2data/tasks/registry.py)
- [实际工作流及发布后验收](../pipelines/video2data/workflows/web_video_to_dataset/workflow.py)
