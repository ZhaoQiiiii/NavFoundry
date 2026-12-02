# 9 条存量生成视频接入

本分支复用 `BaseWorkflow`、`DroneTask`、本地存储和 OpenLineage outbox。
输入是已经生成的视频和对应生成记录。只使用 CPU；不调用生成模型、Pi3 或训练服务。

## 2026-10-20 已运行的批次

- 检查页面：<http://127.0.0.1:8112/>
- H20：`h20-lineage`，`1.13.198.68`
- 独立代码：`/home/ubuntu/miles-minimax-import-20261020`
- 输入副本：`/diff/workspace/miles-drone-lineage-inputs/minimax_9_20261020`
- 运行与发布：`/diff/workspace/miles-minimax-review-20261020`
- Run：`d6b7f7da-9dcc-4bd5-8cd6-8e020141d6f7`
- Namespace：`wfzf_minimax_existing_9_20261020`

这批从 A100 的 `global_camera_scene_9x20_20261020_124648` 中每类取一条，
共 9 条、1,677 帧。不是整个生成批次的验收结果。

## 页面怎么用

1. 顶部四个节点分别说明导入、文件质检、关联 AI 初审、冻结检查集的输入和输出。
2. 左侧选择视频。视频保留原始字节和完整时长，不转码、不裁切。
3. 拖动进度条，下面的来源表同步显示原始帧号、PTS、A100 原路径、H20 副本、
   文件哈希、生成 ID、Prompt ID、本次 Run、算子版本和代码摘要。
4. 展开“文件质检”和“16 帧初审证据”，检查实际结果。
5. 人工看完视频后可填写姓名、结论和依据，再提交复核。
   每次提交生成独立记录和血缘 Run，不修改已冻结清单。
6. 顶部可打开真实 Marquez 图、Dataset Manifest 和独立验收记录。

人工姓名是本地自报，不是企业身份认证。页面只绑定回环地址，通过 SSH 隧道访问，
没有开放给公网或厂商。不要改成公共免鉴权服务。

## 验证结果与边界

- 9 条原文件与发布副本的 SHA-256 一致。
- 9 条完整解码通过；尺寸、帧率、帧数、时长与生成记录一致；PTS 严格递增。
- 1,677 条帧级映射来自原始视频 PTS，不是估计轨迹或 ROS 时间。
- 4 个阶段 Run 和 1 个父 Run 的状态、输入输出以及 Manifest 哈希均从 Marquez 重新查询通过。
- AI 初审记录来自前一轮 16 帧视觉检查：5 条保留候选、2 条待复核、2 条建议剔除。
  本轮仅将这些证据按文件哈希和生成 ID 绑定入库，没有重新调用 VLM。
- 初次发布时人工复核为 0 条。页面提供真实保存接口；测试没有伪造业务人工复核。
- 重新生成、Pi3、自动语义重标注、任务切分、训练和 TOS 上传均未执行。
- 原始生成代码版本未核实，模型权重哈希未提供，授权状态待确认。
  本次处理代码已归档，但不能据此宣称原生成过程可完全重现。
- 所有样本 `training_eligible=false`。文件检查通过不等于动作或物理一致性通过。
- 本次串行处理，未执行 Ray 分布式调度、GPU 计算或整条工作流断点续跑测试。

## 文件与血缘

```text
历史生成视频和参数（只登记，不重跑）
  → 导入：Asset、合成 Episode、来源记录摘要
  → 文件质检：原视频、逐帧映射、预览抽帧、质量结果
  → 关联 AI 初审：候选结论、判断依据、人工待确认
  → 冻结检查集：Manifest、JSONL、参数、代码包
  → 人工确认：另存 Review 版本，关联原检查集
```

父 Run 和阶段 Run 使用同一个最终 Dataset 节点；从产物可逆向看到所有实际执行阶段。
未执行步骤只显示状态，不发送虚假的完成事件。

`published/<run_id>/` 是固定清单和产物；`runs/<run_id>/` 保留配置、阶段结果、outbox 和验收记录。
人工记录另存 `reviews/<run_id>/<review_id>.json`，其 outbox 独立保存。

## 运行与回查

在 H20 的独立代码目录运行：

```bash
export PYTHONPATH=/home/ubuntu/miles-minimax-import-20261020
PY=/home/ubuntu/miles-drone-lineage-repro/venv/bin/python
CFG=/home/ubuntu/miles-minimax-import-20261020/config.json

# 新建处理 Run，不覆盖已有发布结果
$PY -m drone_pipeline.multisource.generated_video run --config "$CFG"

# 从文件和 Marquez 重新检查；不重新处理视频
$PY -m drone_pipeline.multisource.generated_video verify --config "$CFG"

# 只重放持久化事件，随后重新验收
$PY -m drone_pipeline.multisource.generated_video replay-lineage --config "$CFG"
```

服务器页面由独立用户服务 `minimax-existing-drone_pipeline.publication` 维护，监听 `127.0.0.1:18112`。
现有 Marquez API/Web 保持原来的 `15000/13000`，旧演示未替换。

Mac 隧道断开后，在空闲本地端口重新连接：

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8112:127.0.0.1:18112 \
  -L 127.0.0.1:13000:127.0.0.1:13000 \
  -L 127.0.0.1:15000:127.0.0.1:15000 h20-lineage
```

若某端口已由现有隧道占用，先核实来源，复用对应转发；不要终止其他演示。
`127.0.0.1` 链接只对当前电脑有效，不能直接发给别人当外网地址。

## 本地检查

`tests/test_generated_video_import.py`：9 个合同测试，覆盖输入哈希、初审绑定、
损坏样本隔离、未执行状态、人工复核校验及追加记录不覆盖冻结产物。

工作目录 `work/minimax_import_20261020/verify_page.cjs`：
逐条验证 9 个视频可播放，首帧、第 55 帧和末帧的拖动与回查，媒体 Range、
越界保护、跨站写入拒绝、移动端布局，以及 5 个真实血缘 Run。
页面检查不向业务批次写入人工结论。
