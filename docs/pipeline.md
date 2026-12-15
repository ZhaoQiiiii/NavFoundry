# 视频数据清洗流程

managed 视频主线固定为 **4 个核心阶段**，顺序由 [VIDEO_ORDER](../pipelines/video2data/tasks/registry.py) 定义，`Workflow.execute()`（[workflow.py](../pipelines/video2data/workflows/web_video_to_dataset/workflow.py)）按序执行；`export` 是终态操作，不是阶段。阶段执行成功、样本合格、训练可用是三件独立的事。

## 主流程

```text
原始 MP4
  ├─ prepare_video.py        单视频 → runtime config（可选）
  ├─ run_video_dataset.py    推荐端到端：run config → runtime → Workflow → sequence export
  ├─ web_video_to_dataset    init / step / result / stages 单步入口
  ├─ batch.py                多数据集批量入口，每个数据集跑同一套核心阶段
  └─ framework --workflow video_to_review  冻结 runtime 后转交同一 Workflow
        ↓
register → quality → analysis → vipe → export
        ↓
sequence 数据集
```

`run_video_dataset.py` 是推荐端到端入口，从统一 YAML 生成 runtime、运行 4 个核心阶段并导出 sequence 包；`prepare_video.py` 只生成输入配置；`batch.py` 按数据集复用同一套阶段；`framework` 只负责冻结和分发，`plan` 不写运行产物。

## 四个核心阶段

| 阶段 | 键 | 做什么 | 主要输出 | 相关配置 |
| --- | --- | --- | --- | --- |
| 1 登记 | `register` | 校验 MP4 和 sidecar 的 SHA-256，复制并记录来源 | 输入行、来源记录 | `run`；`sources.video.source_kind`（仅 `prepare_video.py`） |
| 2 画质 | `quality` | 解码、帧数/PTS，标记模糊、过暗、过曝、冻结、闪烁候选 | QC 指标 | `cleaning.quality` |
| 3 分析范围 | `analysis` | 按镜头变化和时间边界划定范围，只写范围 | 分析窗口 | `cleaning.segmentation` |
| 4 轨迹估计 | `vipe` | 固定使用 ViPE 估计相机运动 | 估计轨迹、深度/位姿产物 | `models.vipe` |

`vipe` 是保留的历史阶段键，当前固定使用 ViPE。`export` 把通过验证的窗口写成 `dataset_<id>/video_<sha>/sequence_<id>/`，不重新运行模型。

## 已从 managed 主链删除

以下阶段不再执行，也不会出现在完成判定、managed 报告或复核页中：

- `duplicates`：需要查重时由外部批次工具处理；
- `caption` / `semantic_gate`：不再生成文字描述或做语义一致性检查；
- `segments`：不再生成复核 MP4；
- `publish`：由 `export_sequence_dataset` 和数据集索引替代。

`models.qwen` 配置仍保留给旧 `video_curation` 兼容链路使用；managed 主链不调用它。

## 主线以外

`init` 冻结配置、输入和代码身份并创建 Run；`stages` / `result` 只读查看；`verify` / `trace` 做发布后验收和来源回查；`replay-lineage` 只补发已落盘事件。

视频生成、专项筛查、ROS bag → BEV、background studio 是其他分支，不接入这 4 个阶段。`action_align`、`safety_event_annotate`、`event_clip` 仍标记为未实现。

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
| `cleaning` | `quality` 的画质参数、`analysis` 的镜头检测和范围参数 |
| `models` | `vipe` 的 ViPE 配置；`qwen` 只服务旧 `video_curation` |
| `export` | sequence 包导出，不是第 5 个阶段 |
| `sources` | `prepare_video.py` 的 `source_kind` |
| `workflows.video_to_review` | framework 校验 `stages`；`runtime_overrides` 只被 `prepare_video`、`batch`、framework 使用，`run_video_dataset` 不继承 |
| `workflows.caption_multisource` | 仅 legacy 批量入口；已从 `base.yaml` 移除 |
| `tasks.*`、generated/ROS workflow、background studio | 不属于 managed 主流程；已从 `base.yaml` 移除，需要时单独提供分支配置 |

输入记录至少包含 `sample_id`、`kind`、绝对 `path`、SHA-256、来源及授权说明。

- **generated**：生成意图保存在 `original_instruction`；有生成清单时通过 `upstream` 引用其路径、摘要、Run 和 Dataset ID。
- **spatialvid**：共享 `Workflow` 已不再接受 `kind: spatialvid`，会报 `spatialvid_input_removed`；独立 `multisource` 链路仍保留自己的 SpatialVID 适配。
- **ROS**：沿用 `video2data.config.Config`，Topic、坐标单位和时间源必须实际检查。
- 新来源先写适配器和测试，不能只改 `kind`。凭据只放环境变量，业务路径和模型目录写在派生 YAML，不提交数据或凭据。

## 模型与 GPU

- **`vipe`**：固定使用 ViPE，需要对应权重、版本记录和 GPU；CPU 模式会记录 `blocked`，不能算作完成。
- **`models.qwen`**：仅旧 `video_curation` 的标注链路使用；managed 主链不启动该服务。
- **血缘验收**：需要 Marquez 可用；Marquez 不是模型服务。

## 仅视频输入与 sequence 数据集

单 MP4 使用统一 `--config` 入口：`run_video_dataset.py --config <yaml>` 执行 managed 主链路并直接导出 `dataset_<id>/video_<sha>/sequence_<id>/` 连续序列包，不再生成候选包、WAM/VLA 派生或旧 `published/<version>/` 发布物。已有 frozen run 可用 `export_managed_dataset.py export` 纯导出，或 `verify` 校验包；两者都不重跑模型。旧 `--runtime-config` / `--derivation-config` / `--export-config` / `--output-profile` 以及 `build_wam_dataset.py`、`export_dataset_bundle.py` 已下线；`video_curation` 的 sample-level 发布仍保留。包级 `training_eligible=false`，不是训练准入或正式训练发布。详见 [DATASET_FILE_MANAGEMENT.md](../pipelines/video2data/handbook/DATASET_FILE_MANAGEMENT.md)。

## 验证范围

当前 CPU 冒烟验证使用合成视频实跑 `register` / `quality` / `analysis`，并检查产物与页面读取；`vipe` 需要 GPU。测试通过不代表真实数据上的轨迹精度或训练可用性已通过。

- [视频主线单步操作](../pipelines/video2data/handbook/MANUAL_STAGES.md)
- [轨迹模型配置](../pipelines/video2data/configs/base.yaml)
- [阶段注册与执行顺序](../pipelines/video2data/tasks/registry.py)
- [实际工作流及独立验收](../pipelines/video2data/workflows/web_video_to_dataset/workflow.py)
