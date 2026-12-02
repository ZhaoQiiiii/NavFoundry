# 视频清洗与复核一期

使用 H20 已有的 9 条生成视频和 1 条 SpatialVID，不下载新业务数据、不重新生成视频。旧 WM/WAM 默认入口不变。先完成 CPU 基线，再按用户授权释放原有四卡 vLLM 服务，补本地 ViPE 与 Qwen 阶段；不停止旧演示和 Marquez。文末 CPU 记录是独立历史版本，不代表 GPU 版状态。

## 已实现的路径

当前代码顺序：接入登记 → 预处理（解码、PTS、画质、重复候选和镜头索引）→ 时空对齐（ViPE 估计／已有轨迹导入、源帧对应）→ Qwen 标注与语义冲突检查 → 正式切分 → 转换与评估、复核发布。

预处理只保存推理范围，不创建 Segment 或发布切片；模型所需的短视频是用后删除的临时输入。正式切片在标注阶段返回结果或明确失败状态后生成，携带源帧、PTS、轨迹对应和标注引用。当前仍按镜头与最长 10 秒时窗切分，不是任务／动作事件切分。轨迹对齐不等于视频—ROS 精确同步。CPU 模式可发布待补齐的 review 包，但不把未调用模型标成成功。

此调整为 `video-curation-1.1.0`。文末真实 GPU 批次是旧执行顺序的历史证据，不代表新版已经在 H20 重跑；恢复旧批次不能绕过代码摘要检查，采用新顺序需要新 Run。

CPU 模式的 ViPE、Qwen 返回 `blocked/gpu_deferred_by_user`，不会调用模型。GPU 模式先运行 ViPE `pose_only`，再临时启动本机 Qwen3.5-9B 服务；二者串行使用第 0 张卡，结束后释放。独立验收重新读取模型响应、位姿数组和指定 Run 的血缘，而不是只看 `model_called` 标志。是否全部完成以具体运行的验收报告为准。

## 运行位置

- 服务器代码：`/home/ubuntu/miles-video-curation-v1/app`
- 独立 Python 环境：`/home/ubuntu/miles-video-curation-v1/venv`
- 固定输入配置：`/home/ubuntu/miles-video-curation-v1/config.json`
- 处理与发布：`/diff/workspace/miles-video-curation-v1`
- 页面：服务器回环 `127.0.0.1:18113`，经 SSH 隧道映射本机 `8113`。
- Marquez：沿用已有 `127.0.0.1:15000` API；新命名空间，与历史成果分开。

## 常用操作

在 `app` 目录，使用独立环境：

```sh
../venv/bin/python -m drone_pipeline.video_curation inspect --config ../config.json
../venv/bin/python -m drone_pipeline.video_curation run --config ../config.json
../venv/bin/python -m drone_pipeline.video_curation resume --config ../config.json --run-id <UUID>
../venv/bin/python -m drone_pipeline.video_curation verify --config ../config.json
../venv/bin/python -m drone_pipeline.video_curation trace --config ../config.json --sample-id bypassing_objects_958d87e80a7f --frame 90
../venv/bin/python -m drone_pipeline.video_curation replay-lineage --config ../config.json
../venv/bin/python -m drone_pipeline.video_curation publish --config ../config.json
```

每次 `run` 创建新 Run。`resume` 只接受原输入、参数及代码摘要；修改后需要新 Run。本轮视频顺序执行，OpenCV/转码最多两线程，GPU 任务单并发。已成功且哈希校验通过的片段模型结果可以恢复复用，不重复推理。

GPU 配置为 `../gpu/config.json`，上述命令替换配置路径即可。权重锁位于 `../gpu/*-weights.json`；缺少或哈希变化时拒绝执行。ViPE 使用固定源码 commit 的官方 CLI，Qwen 只接受回环地址，离线运行，不自动切换到云模型。Qwen 原缓存未能从官方远端核验每个权重，因此用本地内容 SHA-256 固定版本，不能宣称已经证明远端权重身份。新 GPU 页面使用独立端口，不替换 CPU 页面。

## 看页面的顺序

1. 选择“绕过物体”。视频使用核验过的原字节副本；不是新生成的视频。
2. 看“这条视频实际做了什么”：执行状态与质量结论分开。质检成功不等于画面质量通过，发布成功不等于已经人工审核。
3. 点击片段按钮跳到原视频对应位置。片段只代表分析窗口；不声称完成任务切分或动作识别。
4. 调整帧滑条，点击“回查当前帧”，核对源文件、SHA-256、帧号、PTS、片段、版本和参数。
5. 切到 SpatialVID，查看已有稀疏相机轨迹。没有位姿的帧不显示当前位置、不插值，不使用轨迹估算真实动作或速度。
6. 人工填写姓名、处置和依据后保存。记录追加，旧发布物不变；重新发布生成新版本。测试复核仅针对隔离合成样例，不计入真实人工审核。
7. GPU 版可查看每个片段的 Qwen 描述、一致性结论和证据帧。点击证据按钮定位原视频；当前片段的 ViPE 轨迹与画面联动，不跨镜头拼接。人工修改描述后点击“冻结复核新版本”，再通过版本选择器比较；旧数据包不变。

## 文件含义

| 文件 | 用途 |
|---|---|
| `runs/<UUID>/config.json` | 输入哈希、参数与模型开关 |
| `code_bundle.zip` / `code_manifest.json` | 本次代码快照及摘要，不含凭据 |
| `environment.json` | Python、媒体工具和实际依赖版本 |
| `checkpoint/<sample>/<stage>.json` | 按输入、依赖、代码和参数校验复用 |
| `artifacts/.../frame_metrics.jsonl` | 每帧亮度、模糊等指标 |
| `artifacts/.../segment_*.jsonl` | 输出片段帧 → 源帧和 PTS |
| `artifacts/.../camera_poses.npz` | SpatialVID 原有轨迹与索引，经结构检查 |
| `artifacts/.../vipe/.../pose`、`intrinsics` | 官方 ViPE 输出及调用记录；坐标未做业务标定 |
| `artifacts/.../qwen/.../responses.json` | 两步本地模型调用的原始响应、耗时与用量 |
| `runtime/qwen/service.json` | 本次专用模型服务的启动参数及退出状态 |
| `checkpoint_parts/` | 片段级已校验结果，用于中断后恢复 |
| `outbox/pending` / `outbox/sent` | 先落盘的 OpenLineage 原事件 |
| `published/review_*/dataset_manifest.json` | 固定版本与文件哈希清单 |
| `reviews/<Run>/` | 追加式复核记录 |

## 已知边界

- 画质阈值未做业务 Gold Set 校准，只产生复核提示；近重复检测不是语义去重。
- 镜头边界是自动检测候选，先保守隔离；不是人工确认的任务边界。
- 全部真实样本初始为待人工复核，所有版本 `training_eligible=false`。
- SpatialVID 许可及归档不完整性信息保留在来源记录；不据此授权商用训练或再分发。
- review 页面是 SSH 隧道内的本机演示，不含企业身份认证、多人 RBAC 或公网安全部署。
- 血缘图展示各实际处理阶段；帧级映射保存在清单。不调用的 Qwen/ViPE 不生成成功模型 Run。
- 服务暂时不可达时保留产物与 outbox；仅重放事件，不重新调用算子。
- 同一冻结版本的确定性是文件和样本内容一致，不是要求重新推理结果逐字相同。
- 本轮不做 TOS、训练、Action 标注或 DataLoader。

## 验证

```sh
../venv/bin/python -m pytest drone_pipeline/video_curation/test_curation.py -q
../venv/bin/python -m drone_pipeline.video_curation.acceptance
```

第二条使用隔离合成视频，先写入不可达测试端点模拟断连，再向现有 Marquez 补发到独立测试命名空间；不会停止共享 Marquez 服务。实际样本运行的独立验收见 `runs/<UUID>/reports/verification.json`。报告必须同时看文件、CPU 处理、确定性、血缘、等待 GPU 和训练准入，不能只看图中节点是否完成。

## 2026-10-22 CPU 历史交付记录

- 运行：`20f63b71-5467-443e-859c-d00dabad3f01`
- 冻结版本：`review_4de768476d119a2dc21d408ad04dbf96`
- 10 条真实输入共 2,576 帧全量解码，生成 13 个分析片段；SpatialVID 导入 82 个已有位姿。
- 本轮阈值下没有触发画质异常或重复候选；这不等于任务完成正确，也不代表阈值已通过业务校准。
- 首、中、尾共 30 个帧位置回查通过；6 个已执行阶段的 Marquez Run 输入输出关系查回通过，待发事件 0。
- 29 项测试通过，包含旧位姿格式转换回归；另完成 8 项隔离恢复/补发检查。
- 浏览器验证：播放、拖动到源帧 80、来源回查、SpatialVID 源帧 440 位姿定位、轨迹旋转缩放通过，无页面脚本错误。真实样本未提交测试复核。
- 真实人工审核 0；ViPE 调用 0，Qwen 调用 0；`full_plan_complete=false`，`training_eligible=false`。
- 初次运行因服务器 FFmpeg 4.4 不支持新参数而切片失败；兼容修正后新建 Run，旧失败产物保留，未覆盖。

页面：[复核工作台](http://127.0.0.1:8113/)。血缘：[本版本阶段关系](http://127.0.0.1:13000/lineage/dataset/wfzf_video_curation_cpu_v1_20261022/review_4de768476d119a2dc21d408ad04dbf96?depth=10)。两个入口依赖当前 Mac 的 SSH 隧道，不是公网分享地址。

本地证据位于项目 `deliverables/video-curation-cpu-v1-20261022/`：`verification.json`、`acceptance.json`、`tests.xml`、`browser-check.json`、环境清单和两张页面截图。

## GPU 运行方式与问题记录

GPU 配置不覆盖 CPU 配置。已授权停用的原服务为四卡 vLLM / Qwen3.8-Flash-Next-FP8（8009 端口）；本管线不会自动恢复它，也不会在启动时批量清理机器上的进程。

- ViPE：独立环境 `gpu/vipe-venv`，固定源码 `8c9f36144e08d8f8c8cf60d20ad70c100d9cff07`，官方 `pose_only` 入口。未使用可选 `pose_only_long` 或其 gtsam 依赖。
- Qwen：现有只读运行环境 `/diff/miniconda3/envs/vllm-demo-zm-h20`，模型文件复制到 H20 本地盘的 `gpu/qwen-model` 并重新核验 SHA-256，避免网络盘反复读取大权重。
- 模型服务仅监听 `127.0.0.1:18114`，只在语义阶段启动，结束后自动释放。端口若已被占用会拒绝启动，不替换其他服务。
- 首次 Qwen 试运行暴露了 FlashInfer 编译路径缺失问题；本次专用启动器补运行环境路径，并明确采用 Triton GDN prefill。没有修改共享 vLLM 环境。
- `pose_homogeneous_or_focal_invalid` 表示位姿齐次矩阵或焦距检查不通过。首轮是“垂直运动”和“穿越间隙”的长片段出现负焦距；原始模型输出与日志保留，不能显示成有效轨迹，RGB 仍可进入语义检查。最终批次的情况见下节，不能把首轮计数套到后续运行。
- `annotation_evidence_out_of_range` 表示模型引用了没有看到的源帧，不能把这条描述当作有效证据。修正版在每张输入图前标明原始帧号，并用 JSON Schema 限制证据帧只能从本次抽帧清单中选择；不在模型返回后擅自改写帧号。

首轮 GPU Run `d7d6f8da-1d2b-46a4-8cc3-b616105cb4aa` 已保留为对照：13 个片段实际调用 Qwen，9 个结构化结果通过，4 个因越界引用未通过；11 个生成视频片段尝试 ViPE，9 个通过结构检查。文件、30 个帧位置回查、8 个阶段血缘通过，待发事件为 0，但 `full_plan_complete=false`。不能用这一轮宣称整体验收通过。

与此不同，Marquez 的 COMPLETE 表示该处理阶段已结束并记录产物；样本是否合格还要看复核页、模型校验及独立验收报告。绿色节点不表示所有样本通过，更不表示已可用于训练。

## 2026-10-22 GPU 一期交付

运行 `5221df87-969f-4834-a8ba-f0606b8d7037`，冻结版本 `review_66daddcabdafd1863aacdccdf0205615`。使用原有 10 条视频，未重新生成视频、未扩大业务数据下载。

| 项目 | 实测结果 |
|---|---|
| 接入、完整解码、PTS、质检和切片 | 10 条视频、2,576 帧、13 个分析窗口；原始 PTS 与媒体工具重新读取结果一致 |
| 生成视频轨迹 | 11 个窗口实际运行 ViPE，10 个通过结构检查，共 1,553 帧；“垂直运动”124 帧出现负焦距，隔离几何结果，不删除 RGB |
| SpatialVID | 导入 82 个原有估计位姿；没有位姿的帧不插值、不冒充已有轨迹 |
| 本地 Qwen | 13 个窗口、26 次两阶段响应，13 个结构化结果均校验通过；模型判断相符 8 个、不符 5 个，尚未经人工确认 |
| 来源和血缘 | 首、中、尾共 30 帧回查通过；8 个实际阶段的指定 Run 输入输出关系已从 Marquez 重新查询，待补发 0 |
| 冻结导出 | 重复请求同一版本两次，返回清单相同，原清单摘要及列出的文件校验不变 |
| 测试和复核界面 | 40 项测试、8 项恢复/补发检查通过；隔离页面测试验证复核保存、新版本发布和旧版本回看；真实样本只做只读页面检查 |
| 人工与训练 | 真实人工复核 0，所有样本继续待复核，`training_eligible=false` |

最终 `full_plan_complete=true` 表示本期约定的处理、模型调用、复核功能和回查验收通过，不表示 10 条视频业务质量全部合格，也不表示形成了正式训练集。没有做 TOS、DataLoader、训练、ROS/控制量接入和真实 Action 标注。

第二轮“穿越间隙”的轨迹通过了结构检查，与首轮结果不同。两轮都保留；这也说明重新推理不是确定性导出，结构通过不等于物理准确或模型已经稳定。

### 现在从哪里看

- [新版复核工作台](http://127.0.0.1:8115/)：默认“绕过物体”，视频和 192 帧 ViPE 估计轨迹联动。先点击 Qwen 的证据帧，再点“回查当前帧”，能看到源文件、SHA-256、原始帧号、PTS、片段、参数、模型和代码版本。
- [最终批次 Marquez 血缘](http://127.0.0.1:13000/lineage/dataset/wfzf_video_curation_gpu_v1_20261022/review_66daddcabdafd1863aacdccdf0205615?depth=10)：各处理阶段与输入输出关系。中文解释和样本质量以复核工作台为准。
- CPU 历史页面仍在 `8113`。新页面远端监听 `127.0.0.1:18115`，两者独立，均需本机 SSH 隧道；不是公网共享地址。
- 专用 Qwen 服务在运行后已退出，四张 GPU 均已释放。旧四卡服务按本次授权停止，未自动恢复；Marquez 和历史演示保留。

页面失联时，先检查 SSH 隧道，再检查远端 `review-server-18115.json` 记录的进程；不要批量杀进程。远端页面已停时，进入 `app` 运行：

```sh
../venv/bin/python -m drone_pipeline.video_curation.manage --config ../gpu/config.json --port 18115 --run-id 5221df87-969f-4834-a8ba-f0606b8d7037
```

若端口仍在占用，启动器会拒绝替换。Mac 端通过已验证的 SSH 入口建立 `8115 → 127.0.0.1:18115`、`13000 → 127.0.0.1:13000` 转发即可。重启页面不需要重新调用模型。

### 验收证据

本地 `deliverables/video-curation-gpu-v1-20261022/` 保存 `verification.json`、`release-audit.json`、`tests.xml`、`acceptance.json`、两份实际页面检查、隔离复核测试、页面截图、环境依赖和权重摘要。独立审计逐一对比了 1,553 帧位姿/内参与原始 ViPE 数组、13 条 Qwen 结果与原始响应，并复现负焦距失败原因；没有把适配器的成功标志直接当验收证据。

远端真实运行和原始响应位于 `/diff/workspace/miles-video-curation-v1/runs/5221df87-969f-4834-a8ba-f0606b8d7037`；固定发布包位于同根目录下 `published/review_66daddcabdafd1863aacdccdf0205615`。环境清单记录实际 ViPE 安装代码和依赖，发布包扫描未发现常见凭据模式；此检查不替代正式安全审计。

## 2026-10-22：绕行误判与语义冲突拦截

- 新页面：http://127.0.0.1:8117/ （远端回环 18117，经 SSH 转发）。8115 保留原始发布。
- 新 Run：`ff7d7c32-8fd3-4e92-8375-3a5e78c213bb`；冻结版本：`review_c5ed9b269ffad7e28b05e70618631483`。
- 本次仅执行 `semantic_gate → publish`，沿用原始质检、ViPE 和 Qwen 字节产物，不冒充重新跑过模型。来源发布及其代码、参数、Run 保存在 `upstream` 和 `artifacts/upstream_provenance`。

“绕过物体”的独立描述说“穿过柱子”，指令比对却说“从右侧绕过，完全一致”。原始适配器只检查 JSON 格式和证据帧编号，没有核对两段内容。第二轮接收了原始指令，可能受其引导，但不能据此断言模型内部的唯一原因。

对全部 192 帧顺序看图，更符合镜头从柱子右侧经过，未见明显穿入柱体的画面；这不是整机无碰撞真值。已保存 AI 分析与时间定位按钮，但没有创建人工复核记录。

`semantic_gate.py` 独立保存 `comparison` 原文和 `screening` 有效结论。规则版本 `semantic-conflict-guard-1.0.1`：

1. 穿越实体、物体自动移动等描述不能被后续“相符”静默覆盖；词语规则只发出复核警告，不是穿模检测器。
2. 新推理逐项核对指令、给出帧证据并判断两轮描述是否相互支持；旧返回缺少这些检查时不再自动认定相符。
3. 前后证据冲突时，无论模型最后说相符还是不符，都转无法判断；不会因模型改口而自动剔除。
4. 相机位姿不能证明整机净空。人工复核与训练准入仍独立，`auto_accept=false`、`training_eligible=false`。

本次重筛 13 个片段：旧 8 个“相符”转为待复核，原 5 个“不符”保留模型意见且仍待人工审核。不能将这个计数解释成 8 条视频确实出错。新版提示词另在同一视频实际调用本地 Qwen 两次，仍出现左右方位和平移/转头混淆；保存为独立回归实验，不写作正确标注。

验证：61 项测试通过；30 个首中尾帧回查通过；两项本次阶段的 Marquez 关系可查询、待发送事件为 0；复用产物与旧发布逐文件哈希一致。原视频、原始模型回答、旧版本未修改。证据在 `deliverables/video-curation-semantic-guard-20261022/`。

重新筛查已有固定发布的入口（新建 Run；不重跑 GPU）：

```sh
python -m drone_pipeline.video_curation rescreen --config /path/to/config.json --source-run-id <原Run UUID>
```

使用返回的新 Run 进行 `serve`、`trace`、`verify`、`replay-lineage`；已有发布不覆盖。`full_plan_complete=false` 在派生重筛 Run 中是刻意设置，`current_operation_complete` 只表示本轮重筛与发布验证完成。
