# MiniMax 生成—清洗—血缘小批闭环

生成端复用已交接的代码。发布版使用 `nav_t2v_source_20261022.zip`：保留运行源码及必要依赖资源，移除嵌套 Git 历史和环境文件，原文件摘要在旁边的 provenance 中。使用独立 vendor_cache 解包；旧压缩包和历史 Run 不改动。不是 NavGen 全文复现。

## 本批做什么

Cap3D 最多 24 个候选 → 本地 Qwen 筛选 → 固定 6 个任务 → Qwen 编写与检查 Prompt → MiniMax 真实生成 → 接入、预处理 → 时空对齐（ViPE／源轨迹）→ Qwen 标注与冲突检查 → 正式切分 → 评估、复核与 review 发布。

清洗适配已调整为标注后切分。模型内部推理窗口不作为正式 Segment 发布；最终片段保留对应的轨迹和标注引用。下文 6 条实跑结果是原顺序的冻结批次，不因代码顺序调整而改写。本轮顺序修改未重新生成视频或重新调用 GPU 模型；新版实跑必须新建 Run。

前进 2 条，横移左右各 1 条，绕行左右各 1 条。前两类 124 帧，绕行 192 帧；832×480、24 FPS。8 步 LoRA 的接口参数是 9 个 sigma 点，必须从运行记录确认实际执行了 8 次去噪，而不是只看请求参数。

2026-10-22 用户确认：两条绕行都使用现有户外物体；前进、横移原有室内／室外安排不变。不扩大 24 条候选，也不改变 6 条总数。原筛选得到的 9 个物体按输入、模型和清单哈希核验后导入，页面标为“沿用物体筛选结果”，不重复计为新模型调用。

本次调整使用 `config-outdoor-v2.json`，对应批次 `d50b1d0c-1c96-46a4-84df-83f9cf414793`。旧批次 `f69ef3a7-dfa2-4dd8-824e-7c62295f828d` 保留任务规划失败记录，主流程标为 `ABORTED`，由新批次引用已完成的物体筛选结果。实际生成和验收结果以新批次的 `driver.log`、`stages/` 和 `verification.json` 为准。

## H20 目录

- 新应用：`/home/ubuntu/miles-navgen-poc-v1/app`
- 独立解释器：`/home/ubuntu/miles-navgen-poc-v1/minimax-env`；依赖只读引用现有 Python 3.13 包，版本和元数据摘要另存 `environment.json`。不修补同事旧环境。
- 参数：`/home/ubuntu/miles-navgen-poc-v1/config.json`
- 生成：`/diff/workspace/miles-navgen-poc-v1/generation/runs/<run_id>`
- 清洗与发布：`/diff/workspace/miles-navgen-poc-v1/curation`

模型通过回环地址调用，不回退云端。启动前检查卡是否空闲；只管理本任务启动的进程。

## 操作入口

在新应用目录，使用 `/home/ubuntu/miles-video-curation-v1/venv/bin/python`：

```bash
python -m drone_pipeline.nav_generation.pipeline prepare --config /home/ubuntu/miles-navgen-poc-v1/config.json
python -m drone_pipeline.nav_generation.pipeline text --config /home/ubuntu/miles-navgen-poc-v1/config.json
python -m drone_pipeline.nav_generation.pipeline generate --config /home/ubuntu/miles-navgen-poc-v1/config.json
python -m drone_pipeline.nav_generation.pipeline curate --config /home/ubuntu/miles-navgen-poc-v1/config.json
python -m drone_pipeline.nav_generation.pipeline verify --config /home/ubuntu/miles-navgen-poc-v1/config.json
```

除 `prepare` / `run` 新建批次外，其余操作默认读取 `latest_generation.json`；可明确传 `--run-id`。`run` 执行全链，`resume` 恢复已有批次。不要用 `run` 代替恢复，否则会创建新批次。

恢复本次户外绕行批次时，将上述命令的配置换为 `/home/ubuntu/miles-navgen-poc-v1/config-outdoor-v2.json`，并显式指定 `--run-id d50b1d0c-1c96-46a4-84df-83f9cf414793`。若 `driver.json` 对应进程仍在运行，不要另启同批任务。

权重清单未完成时可执行文本阶段，但不能开始生成。代码或配置变更后旧批次拒绝恢复，必须建新版本，不能删掉身份校验来硬跑。

## 恢复与检查

- 生成视频先比哈希、完整解码，再复用。
- 取得服务任务 ID 后只查原任务，下载中断不重复提交。
- `submit_unknown` 表示请求可能已被服务器接受；保留现场，不自动再发一次。
- 等待或提交不明会保留本任务的生成服务，恢复时核对进程身份。若服务已丢失、原任务无法查询，停止并说明原因，不偷偷重生成。
- `replay-lineage` 只重放本批生成端 outbox。清洗端用原有 `video_curation replay-lineage`；两者都不调用模型。
- 冻结的 `generation_manifest.json` 与清洗输入逐条一致。Dataset 名称为 `generated_<清单SHA256>`，不是单独画一条连线。

## 页面怎么看

“生成来源”显示物体、任务、方向、Prompt、seed、实际服务任务和模型清单；清洗、ViPE 和 Qwen 是生成后的独立检查。帧回查包含原视频哈希、原始帧号和 PTS，并带回完整生成记录。

文件可读、模型判断相符、人工认可、训练可用是四件事。当前始终发布 `review`，不把 Qwen 结论当作无碰撞真值。没有真实人工操作就保持待复核，训练准入关闭。

测试里的合成视频、模拟 HTTP 和复核记录不计入六条真实生成结果。验收以真实生成、轨迹、Qwen 原始响应、文件哈希和 Marquez 指定 Run 的查询为准。

本轮不执行风格扩增、镜像／时间反转、Pi3、模型训练、真机部署或 TOS 上云。

## 2026-10-22 实跑结果

- 生成批次：`d50b1d0c-1c96-46a4-84df-83f9cf414793`。
- 清洗批次：`4897ba3c-b9e1-454c-96e1-30fbfd48abb8`。
- 冻结版本：`review_610dc3d249c9f0410f33e01c8fb975c6`。
- 6 条新视频，880 帧完整解码；每条两个 rank 均记录实际去噪 8 步。
- 6 个分析片段实际调用 ViPE，880 个位姿及内参通过结构与来源映射检查。
- 6 个片段实际调用本地 Qwen，两阶段共 12 次视频检查响应。规则后的结果：2 条相符候选、1 条不符、3 条无法判断。人工复核仍为 0、训练准入仍为 false。
- 独立验收读取实际文件及 Marquez：生成 4 个阶段、清洗发布 9 个阶段关系可查；18 个首中尾帧可回查，待发事件为 0。depth=20 的血缘图可追到 Cap3D 来源。
- 重复导出收据与冻结清单一致；浏览器实测播放、拖动、轨迹联动及帧 0/96/191 的回查，PTS 分别为 0/4/7.958333 秒，没有写入人工复核意见。

工作台是 H20 的回环端口 `18118`，本机 SSH 隧道入口 `http://127.0.0.1:8118/`，不是公共链接。H20 验收证据在生成目录的 `verification.json` 及清洗目录的 `reports/`；页面测试和 UI 补丁另存，不修改冻结处理代码快照。
