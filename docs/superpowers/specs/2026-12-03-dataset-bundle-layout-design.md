# 标准候选数据包结构设计

日期：2026-12-03。状态：方案待实施。

## 目标与范围

以 `datasets/vipe-remote-demo-20261203` 为参考，保留 `dataset / metadata / reports` 的职责划分，将共享数据、用途索引和包内相对引用标准化。提供仓库正式编排入口，自动完成现有清洗、WAM/VLA 派生和标准候选包导出，不再依赖远端验证脚本或人工移动文件。

本期只发布标准候选包。人工审核页面、审核操作、审核记录格式、训练准入规则、正式训练发布格式及其 loader 均不修改。现有 review 包、derived 目录和历史测试数据保持原样。

## 方案选择

采用最终统一导出层：读取冻结 review 包和已完成的派生目录，复制所需数据并生成独立清单与索引。现有处理阶段继续写自己的运行目录，统一导出在 `build / annotate` 之后执行。

不采用逐阶段改写目录：这会同时影响 checkpoint、恢复、冻结清单、Web 回查和历史版本，而不会改善模型效果。

不采用长期人工整理：它无法稳定验证文件对应关系，也容易出现格式化后哈希未更新的问题。

## 输出结构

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
│   ├── provenance/                 # 身份、代码、参数、模型版本
│   ├── model_outputs/              # 上游原始模型输出，可不存在
│   ├── evidence/                   # 已有模型请求、响应和证据帧
│   └── path-mapping.json
└── reports/
    ├── metrics/
    ├── logs/
    └── summary.json
```

没有内容的可选目录不创建。WAM/VLA 共用媒体和轨迹，以不同索引表示用途，不创建空 `vla/`，也不将全部内容放进 `wam/`。本期不新增 `metadata/reviews/`：已有审核记录作为父包清单证据按原字节保留，不建立第二套审核状态。

原始视频只从冻结包中的 register artifact 取得，不依赖 `source.path` 指向的原始输入文件仍然存在。同一原始视频按内容哈希生成 `asset_id`，在包中只复制一次。没有原始素材的旧包明确记录缺失；不从任意绝对路径补文件。

## 数据契约

### 包清单

`dataset/manifest.json` 使用 `schema_version = zerofoundry-candidate-bundle-v1`，记录：

- `bundle_id`、`bundle_kind = candidate`、`complete`、`training_release_created = false`、`training_eligible = false`。
- 父包版本、父 manifest SHA256、派生 ID、派生 manifest SHA256、导出器版本及代码摘要。
- 实际存在的 profile、各类记录计数、入口索引相对路径、缺失项摘要。
- `files`：除本 manifest 自身以外的全部包文件，路径相对于包根，包含字节数和 SHA256；覆盖 README、STATUS、metadata 和 reports。

`complete` 只表示本包文件及引用完整，不表示人工审核、物理精度或训练准入通过。`STATUS.json` 从清单及原资格结果派生；不手写审核结论。每个 profile 的既有 eligible/reasons 原样保留，不能因为本包是 candidate 而改写原审核证据。

### 索引

所有可执行读取路径相对于包根；不得包含绝对路径、`..` 或指向包外的符号链接。远端绝对路径只能作为 metadata 中的来源字符串，不参与数据读取。

`segments.jsonl` 每项至少包含 `sample_id / asset_id / segment_id / analysis_window_id / coordinate_frame_id`，源帧半开区间、视频/映射/轨迹/描述的相对路径；可选数据不存在时给出 null 和原因。

`wam_windows.jsonl` 保留现有窗口 ID、profile、坐标域、尺度域、split、历史/未来源帧与 PTS。增加对应 segment、视频路径及 `history / future` 映射：每项包含源帧号、局部帧号、源 PTS、clip PTS。标签引用使用 `file + row_indices`，明确对应 NPZ 中的行。

`vla_tasks.jsonl` 每个 task 保存 instruction 引用和逐锚点 `observations`。每个 observation 独立保存视频、source_frame_range、history 映射、anchor_frame_index、goal 及目标 NPZ 行引用。最后一个历史源帧必须等于该目标锚点。沿用现有 goal_camera、units、metric_ready、scale_domain_id 等字段，不进行尺度修正。

轨迹标准 NPZ 按坐标域独立保存 `c2w / intrinsics / source_frame_index / source_pts_seconds`。坐标轴、单位、估计来源和尺度声明由 segments 索引引用；不拼接独立轨迹域。

标签 NPZ 复制派生文件原字节，字段、有效性、行顺序和数值不变；没有有效标签时仍使用上游合法的空数组结构。索引只引用实际存在且可映射的行，无法映射的候选显式记录到报告，禁止静默重锚定。

### 证据和身份

父包及派生 manifest 按原字节保留在 metadata，作为上游证据，不把它们冒充新目录的清单。`path-mapping.json` 逐文件记录包内路径、上游角色、上游相对路径、原哈希、新哈希、变换类型；复制文件必须字节一致。新生成索引和轨迹另记 `generated`，不能声称保留了原文件哈希。

model_outputs/evidence 从父清单和派生清单枚举收集，不从日志或 JSON 中猜测外部路径。两处来源的证据用不同前缀避免覆盖。日志仅收集冻结包内已有日志；本期不抓取未冻结的远端运行目录。

模型权重清单和配置引用允许作为来源信息保存，但包中不包含模型权重、API key、环境变量快照或 SSH 凭据。

## 发布和读取约束

`bundle_id` 由 layout 版本、导出器代码摘要、父 manifest SHA256 和派生 manifest SHA256 生成，不包含输出根路径、当前时间或随机 UUID。导出器代码摘要由 contract 与 exporter 两个模块的固定相对文件名和 SHA256 组成，排序后取 digest；导出逻辑修正不会误复用旧包。报告中的生成时间等非确定内容不参与身份；已有目标先完整验签，成功复用，损坏则报错，不覆盖重建。

使用同一文件系统中的 staging，复制、生成索引、验签通过后整体 rename。禁止覆盖已有冻结版本；禁止将视频或可修改 JSON 硬链接到上游。输出路径不得与任何输入冻结包相互包含。

新增只读候选检查/读取接口，支持移动目录后离线读取，不调用模型、不访问 Marquez，不赋予训练资格。现有正式训练 loader 保持不变，不自动接纳 candidate 包。

## 自动编排

新入口 `scripts/pipeline/run_video_dataset.py` 接收 runtime 配置、derivation 配置、输出根，依次调用现有 `Workflow.execute`、`build_wam_dataset(build)`、配置了 annotation model 时的 `annotate`，最后导出 candidate。

旧 `run_stage.sh`、工作流 STAGES、`build_wam_dataset.py` 的三种 action 和训练发布行为保持兼容。新入口成为文档中推荐的端到端入口；显式导出入口也能只整理已有冻结结果，不重跑 ViPE/VLM。

必要模型阶段失败、blocked 或 annotate.ok=false 时，新入口退出非零，保留已有运行诊断，不输出声明 complete 的标准候选包。没有配置 annotation model 时可导出 build 版本，指令缺失保持缺失；不偷偷借用其他运行的指令。语义 uncertain 和缺少人工审核不妨碍生成候选包。

本期不增加新的全局 checkpoint 系统，不改已有十阶段血缘协议，不增加新的后台服务或远端自动部署。

## 验收与非目标

验收包含：确定性重跑、父包不变、离线搬迁读取、多视频无文件名冲突、跨片段/跨域保护、缺失项显式化、篡改检出、失败不伪装成功，以及旧审核/严格导出测试不变。

真实验收使用现有远端 canonical review 包与 annotate 派生目录；本地重排展示包没有原始 canonical 结构，不能直接作为 exporter 的输入。无需再次租卡或推理；先对已有冻结结果执行纯导出验证。

采样时长调整、语义门控算法优化、米制尺度校准、人工审核功能和训练实验均不属于本计划。当前 demo 的 427 窗口、3416 运动标签、427 目标应保持数值不变。
