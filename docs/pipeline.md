# 视频数据清洗流程

`runtime/` 的视频处理主线有 **10 个阶段**，顺序由 [VIDEO_ORDER](../runtime/drone_pipeline/tasks/registry.py) 和实际工作流共同约束。它们包括清洗、轨迹对齐、标注、片段导出和复核包发布，不等同于仓库全部分支的阶段总数。

- **phase 1: 登记输入（`register`）** — 校验原始 MP4 和配套文件的 SHA-256，复制到运行目录，记录数据来源。
- **phase 2: 检查画质（`quality`）** — 逐帧解码，核对帧数和时间戳，标记模糊、过暗、过曝、冻结和闪烁的候选区间。
- **phase 3: 检测重复（`duplicates`）** — 用 SHA-256 找完全相同的文件，用画面 pHash 找近似重复候选，保留原始文件。
- **phase 4: 划定分析范围（`analysis`）** — 根据镜头变化和时间戳断点，记录每段的起止帧和时间。此时只写分析范围。
- **phase 5: 来源轨迹导入与帧对齐（`source_pose`）** — 当前适配 SpatialVID 的位姿、相机内参和帧索引，检查并关联视频帧与 PTS；其他来源记录为不适用。来源轨迹是估计值，不等同于真实飞控状态。
- **phase 6: 相机轨迹估计／适用性检查（`vipe` / `trajectory`）** — SpatialVID 保留来源轨迹，本阶段记录不适用；其他来源按配置调用 ViPE、Pi3 或 Pi3X。不是来源轨迹导入失败后的自动补估机制。输出为估计相机运动，不是真实控制指令。
- **phase 7: 内容标注与参考要求比对（`qwen` / `annotation`）** — 调用 VLM 生成 Caption；存在参考描述、指令或原始 Prompt，且配置启用比对时，再进行比较。保存模型原始回答和证据帧，可按配置追加画面专项检查。
- **phase 8: 筛查标注证据（`semantic_gate`）** — 检查模型结论与证据是否一致，将冲突或证据不足的样本标为待复核。
- **phase 9: 复核片段导出（`segments` / `segmentation`）** — 在前述步骤之后，按分析范围导出 MP4，附上逐帧来源映射、标注和轨迹引用及其执行状态。切片函数并不要求所有轨迹、标注或语义意见均通过；生成片段不代表样本合格。当前不是事件或原子动作级切分。
- **phase 10: 冻结发布与发布后验收（`publish`）** — 将片段、质检结果和 Manifest 冻结到 `<root>/published/review_<版本摘要>/`，随后补发血缘事件，自动执行文件、结果一致性及血缘验收，记录到 `runs/<RUN_ID>/reports/verification.json`。冻结成功和完整验收通过分别判断；发布物仍用于复核，不自动获得训练准入。

`vipe`、`qwen` 是保留的历史阶段键，不保证实际模型为 ViPE 或 Qwen；`trajectory`、`annotation`、`segmentation` 是单步入口别名，实际模型以配置和运行记录为准。

## 主线以外的操作

- **运行前初始化 `init`**：冻结配置、输入及代码身份，创建 Run，不执行处理算子。
- **人工复核 `review`**：独立记录人工意见；复核后可通过独立的 `publish` 命令生成新发布版本，与首次 `step --stage publish` 区分。
- **独立验收 `verify` 与来源回查 `trace`**：可在发布后单独运行；首次发布流程也会自动调用验收。
- **血缘补发 `replay-lineage`**：只交付已落盘事件，不重新运行算法或模型。

视频生成、专项筛查、ROS bag → BEV 是其他分支，不应作为额外阶段直接接到以上列表。注册表中的动作对齐、安全事件标注、事件切分仍标记为未实现，不计入已有能力。

## 仅视频输入与派生训练候选

用户只提供一段 MP4 时，可先用 `scripts/pipeline/prepare_video.py` 生成 runtime 配置，再复用上面的 10 阶段主线。复核包冻结后，推荐用 `scripts/pipeline/run_video_dataset.py` 自动执行现有清洗/发布、WAM/VLA 派生和标准候选包导出；已有冻结结果也可用 `scripts/pipeline/export_dataset_bundle.py export/verify` 只整理或验包，不重跑模型。

候选包写入 `<output-root>/candidate_bundles/<bundle_id>/`，包级 `training_eligible=false`、`training_release_created=false`，仅供检查/预览；它不是正式训练发布。`scripts/pipeline/build_wam_dataset.py --action export --require-eligible` 仍是严格训练发布路径，人工审核和训练准入规则未改变。

派生入口不新增主线阶段，也不改变 `full_plan_complete` 或复核包 `training_eligible=false` 的旧含义。详细命令、数据合同、失败恢复与未验证项见 [VIDEO_ONLY_WAM.md](../runtime/handbook/VIDEO_ONLY_WAM.md)；候选包格式与命令见 [DATASET_BUNDLE.md](../runtime/handbook/DATASET_BUNDLE.md)。

## 各阶段的模型与服务依赖

主线中直接运行学习模型的是 **phase 6 和 phase 7**。其他阶段主要使用文件校验、视频处理、数值计算或规则检查；部分阶段仍需上游模型产物才能完成业务流程。

| 阶段 | 是否需要模型推理 | 当前实现及部署要求 |
| --- | --- | --- |
| phase 1 接入登记 | 不需要 | CPU 文件校验和来源登记 |
| phase 2 画质检查 | 不需要 | FFmpeg/ffprobe、OpenCV 等解码与画质指标，不需要额外部署画质模型 |
| phase 3 重复检测 | 不需要 | SHA-256、pHash 比较，不需要 embedding 模型 |
| phase 4 分析范围划分 | 不需要 | PySceneDetect 的内容变化检测及规则，不需要部署场景识别模型 |
| phase 5 来源轨迹导入 | 不需要 | 读取已有 SpatialVID 轨迹，使用数值计算完成转换和校验 |
| phase 6 相机轨迹估计 | 适用时需要视觉模型 | ViPE、Pi3、Pi3X 三选一；需要相应权重、版本记录和 GPU 环境。ViPE 通过推理进程运行；Pi3/Pi3X 使用对应 worker/服务。SpatialVID 复用来源轨迹时不运行估计模型 |
| phase 7 内容标注与比对 | 需要支持图像输入的 VLM | 可部署本地 Qwen，或接入兼容的共享模型接口；不要求在运行管线的机器上自行部署 LLM |
| phase 8 语义与证据检查 | 不新增模型调用 | 对已有标注结果运行规则检查；没有模型结果时会记录阻塞 |
| phase 9 复核片段导出 | 不新增模型调用 | 视频切片、映射与引用写入；保留上游执行状态，不替代质量验收 |
| phase 10 发布与验收 | 不重新推理 | 文件冻结、哈希及既有模型记录核对；完整血缘验收需要 Marquez 可用，Marquez 不是模型服务 |

### 模型配置注意事项

- **轨迹模型不是 LLM。** phase 6 使用视觉几何／相机运动估计模型，不能简单按“是否小模型”判断资源需求；当前接线要求 `gpu_enabled: true` 才实际运行非 SpatialVID 轨迹估计。
- **标注需要 VLM，不是任意文本 LLM。** phase 7 需要实际支持多帧图像输入及所需结构化输出的模型服务。
- **本地标注模式**：当前实现校验 `Qwen/Qwen3.5-9B`，需要固定 revision、权重哈希清单、GPU 推理环境和可用服务。仅修改模型名称不代表支持另一种本地部署。
- **共享标注模式**：配置 `qwen.mode: shared`，填写实际 endpoint、模型版本、服务能力与凭据环境变量。此模式允许管线设置 `gpu_enabled: false`，由远端服务承担推理；仍需验证真实多帧请求、输出格式与配额。参见[共享服务配置样例](../runtime/drone_pipeline/configs/tasks/shared_qwen.example.yaml)。
- **CPU 模式不等于自动省略模型后仍可完整验收。** 本地模型未启用时，对应步骤会记录阻塞或不适用，单步入口还会检查前置清单；不能将其算作完成全部 10 阶段。

如需先验证基础环境，可使用短视频运行 phase 1–4，不必部署模型。若使用 SpatialVID 来源轨迹并接入共享 VLM，可避免在管线机器上部署本地轨迹与标注模型；输入、模型接口及发布验收依赖仍需就绪。

## 验证范围与入口

当前 CPU 冒烟验证使用 23 帧合成视频，实跑 phase 1–4，并检查产物与页面读取；不代表轨迹估计、VLM、完整发布或真实数据筛查准确率已通过。

- [视频主线单步操作](../runtime/handbook/MANUAL_STAGES.md)
- [轨迹模型配置说明](../runtime/drone_pipeline/configs/tasks/camera_pose.example.yaml)
- [阶段注册与执行顺序](../runtime/drone_pipeline/tasks/registry.py)
- [实际工作流及发布后验收](../runtime/drone_pipeline/workflows/web_video_to_dataset/workflow.py)
