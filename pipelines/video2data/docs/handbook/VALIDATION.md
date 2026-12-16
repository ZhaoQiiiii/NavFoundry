> 历史记录：本文描述 2026-12-15 之前的运行；`source_pose` 与 Pi3/Pi3X 已从当前代码删除，保留内容仅用于追溯。

# 本版运行和验收记录

本版交付的是可扩展的数据处理框架，以及两条真实样例流程的验证记录。不是全量生产平台，也不是训练集验收。完整运行证据保存在 H20；仓库只保存代码、配置模板和摘要，不上传视频、bag、模型权重或凭据。

最新补充：[2026-10-23 SpatialVID 五样本及共享 DeepSeek 实测](SPATIALVID_BENCHMARK.md)。共享视觉端点已完成本次联调，7 个窗口、14 次请求均返回可解析结果；下文早期“共享接口未联调”的记录保留为历史状态。

## 1. 实际跑了什么

| 验证项 | 结果 | 不能据此声称的事情 |
|---|---|---|
| 视频主线 | 9 条已有生成视频 + 1 条 SpatialVID；10 条均完成登记、预处理、对齐/轨迹尝试、标注、切分、review 发布 | 本次没有重新生成 MiniMax 视频 |
| Qwen | 13 个分析窗口均实际调用本地 Qwen3.5-9B，并取得可解析的两阶段结果 | 可解析不等于语义正确 |
| ViPE | 11 个生成视频窗口均实际尝试，9 个通过结构检查；SpatialVID 导入原有轨迹 | 估计轨迹不是动作真值、米制距离或无碰撞证明 |
| 语义筛选 | 13 个窗口：3 个相符、2 个不符、8 个无法判断；保留前后矛盾与证据不足原因 | 不能把 10 条视频都算作合格 |
| 人工复核 | 真实样本 0 条人工确认；全部保持训练准入关闭 | 功能测试不等于人已审核 |
| 文件和回查 | 10 条视频逐一核验源哈希；首、中、尾共 30 帧回查通过；冻结结果连续导出两次摘要相同 | 不要求重新推理逐字一致 |
| 血缘 | 独立查询 Marquez 中对应的 10 个阶段 Run；待发事件为 0 | 不是仅看本地“完成”字段或图上有连线 |
| ROS / BEV | 现有矿下 bag 副本，48 帧、两分块 Ray CPU 处理；文件、来源与指定 Run 血缘回查通过 | 不是全 bag 转换，不是已校准训练几何 |
| 页面 | “绕过物体”实际播放、拖动、首中尾帧回查和轨迹显示通过；无页面 JS 错误，未写人工意见 | 未验证多用户鉴权和公网部署 |

### 保留的失败与修正

第一轮 Run `8373face-fa29-426b-ac35-59d654e940b1` 的 13 个 Qwen 窗口中有 4 个输出被 1200-token 上限截断，因此完整模型验收未通过。原始响应和失败结果保留，没有覆盖。

修正为默认 4096 tokens；仅收到明确的 `finish_reason=length` 时，增加到 8192 重试一次，记录两次调用。新建第二轮 Run 后，13 个窗口均完成结构解析。

第二轮仍有两个 ViPE 窗口未通过 `pose_homogeneous_or_focal_invalid` 检查，分别属于“垂直移动”和“穿越间隙”。这些结果不进入有效几何集合；没有删除源视频，也没有伪造轨迹。模型估计存在波动，不能用第一轮较好的轨迹掩盖第二轮失败。

“绕过物体”的观察含穿过实体的疑点，指令比对又不足以支持安全绕行，最终保持“无法判断 / 待复核”，不直接算相符。

## 2. 如何找到本轮证据

### 视频

- 数据根：`/diff/workspace/miles-drone-data-pipeline-v1/video-v2`
- Run：`be5208d3-627c-4d84-9806-95a894d7a28a`
- namespace：`wfzf_framework_video_v2_20261022`
- 发布版本：`review_7dd06db6df09b6ec0e1cb2f6c650afb7`
- Manifest SHA-256：`545c8dab6decfcf8ff4a2b6ba2a3ba95d57a2e19e6e600cfbad603346fc690af`
- 实跑模型代码：`video-curation-1.2.1`，固定快照位于该 Run 的 `code_bundle.zip`；之后的交付文档和 CLI 验收开关不改变历史快照。
- 固定源码：`/home/ubuntu/miles-drone-data-pipeline-v1/app-v2`
- 运行配置：`/home/ubuntu/miles-drone-data-pipeline-v1/config-v2/video.profile.json`

先看 `runs/<Run>/reports/verification.json`，再看 `published/<版本>/dataset_manifest.json`、`catalog_manifest.json` 和 `samples.jsonl`。`stage_history.json` 保存每步输入、输出、执行状态和独立 Run；每帧详情在映射文件中。

服务器回环演示端口为 18126；当前 Mac 经 SSH 隧道访问 [复核工作台](http://127.0.0.1:8125/)。这是本机入口，不是可直接转发给他人的公网链接。隧道退出后需重新建立。

```bash
python -m video2data.core.framework verify --profile /home/ubuntu/miles-drone-data-pipeline-v1/config-v2/video.profile.json --run-id be5208d3-627c-4d84-9806-95a894d7a28a --require-complete
python -m video2data.core.framework trace --profile /home/ubuntu/miles-drone-data-pipeline-v1/config-v2/video.profile.json --run-id be5208d3-627c-4d84-9806-95a894d7a28a --sample-id bypassing_objects_958d87e80a7f --frame 96
```

示例第 96 帧对应原视频 PTS 4.000 秒。回查应同时返回源文件 SHA、Segment、原帧号、参数、代码摘要、模型版本及对应阶段 Run，而不只是一个文件路径。

### 矿下分支

- 数据根：`/diff/workspace/miles-drone-data-pipeline-v1/mine`
- Run：`95e624a9-e574-415d-9859-e21e8816909b`
- namespace：`wfzf_framework_mine_v1_20261022`
- Manifest SHA-256：`46d60e2da0bd0b3aecc0b1bcd81548b67523dcd798c80c82fcdc82492474ef6c`
- 配置：`/home/ubuntu/miles-drone-data-pipeline-v1/config/framework-mine.profile.json`
- 参数：48 帧、stride 10、256×256 网格、40 个原始坐标单位、两块各最多 24 帧，预览 10 FPS。

预览 FPS 只用于播放；原时间戳保留在映射中。独立验收报告重新读取文件、哈希、数组、视频帧数和 Marquez 的指定运行关系。

## 3. 测试范围

已执行框架合同、共享接口协议、生成适配、视频运行与阶段顺序、血缘协议、交付检查，以及旧基础 Task / Workflow、数据读写、Caption 和目录兼容测试。具体计数及运行环境见同目录的 `evidence/framework-validation.json`。

故障测试使用隔离样例：覆盖非法配置、秘密信息写入、模型超时/截断、非法 JSON、证据帧越界、输入被修改、恢复、outbox 重放和不可变发布等。它们不冒充真实数据或真实人工复核。Ray 集成对照测试有一项因环境开关未开启而跳过；本轮另有实际两分块 ROS 运行证据，两者分别记录。

本轮复用了服务器上已可用的两个 CPU 环境和独立 Qwen / ViPE 环境。新的合并 CPU 环境安装受依赖下载阻塞，没有用“已建目录”冒充安装成功。仓库提供安装清单，干净环境的 CPU 测试由 GitHub Actions 再验证，实际状态以 Actions 为准。

## 4. 还没完成的部分

- 共享 MaaS 视觉模型：适配、鉴权环境变量、限流、重试和回执已实现并做协议测试；实际视觉端点与模型名未确认，尚未联调。服务端全局排队、优先级和多机负载均衡不在本客户端实现。
- 生成支线：交接源码已纳入、统一入口和生成—清洗清单接口已接；本次没有新增 MiniMax 生成，不把历史六条视频写成本轮生成成果。
- TOS、真实 Action、精确视频—ROS 同步、安全事件真值、训练导出/训练、自动规模化 NAS 回流未执行。
- WM/WAM 原业务线已移除；也没有任意 DAG 编辑器或生产级多租户权限。

交付后的下一步是确认共享视觉接口，并用一条隔离样例完成实际服务联调；若继续扩到新数据源，先增加来源合同与验收样例，再加入流程，不需要重搭血缘系统。
# 2026-10-23：职责目录迁移与 Pi3 接入

实际算子已从 `video_curation` 迁到 `video2data/core/stages` 与 `video2data/tasks` 各职责目录，视频编排在 `video2data/core`，复核迁到根目录 `review`，部署迁到 `deploy`，共享基类和 I/O 迁到 `video2data/common/base`、`video2data/common/io`。旧 `video_curation` 包已删除。

本次完整运行：`9cd1bc0b-bc84-4795-892b-3a5940bec36c`，版本 `review_8daae41ef3c4c56432f01a25f02adff1`，命名空间 `wfzf_layout_pi3_review_20261023`。一条既有绕行视频与一条 SpatialVID，合计 2 条、3 个片段；Pi3 64 个估计位姿，来源轨迹 82 个。3 个窗口均实际调用和解析本地 Qwen；2 个不符、1 个不确定，人工复核为 0、训练准入关闭。

独立验收：10 个阶段的 Marquez 输入输出关系通过，pending=0，首中尾 6 次回查通过，同一冻结结果确定性导出通过。浏览器验证播放、拖动、轨迹和帧级回查通过，JavaScript 错误为 0。末帧无估计位姿时留空，不插值或外推。

全流程 331.655 秒，含启动与 I/O；质检 7.118 秒、Pi3 阶段 22.692 秒、Qwen 阶段 270.018 秒、导出切片 18.927 秒。来源为持久化事件时间，不能当作百条数据吞吐基准。

ViPE 使用新目录单独实跑同一绕行视频，获得 192 个有效位姿。期间发现适配文件 `vipe.py` 遮蔽官方包的问题，已修复 CLI 入口搜索路径，并增加回归检查。此 ViPE 单算子对照没有冒充另一条完整血缘工作流。

矿下分支在新目录真实重跑：Run `0f430b8f-e5bb-4d67-8f4a-033fd34f1576`，48 帧、两个 Ray 分块；独立验收 `poc_success=true`、事件 pending=0。原始 bag 和历史发布物保持原字节。

最新算子与批次范围见 [OPERATOR_POC.md](OPERATOR_POC.md)。固定与联合切分策略已验证；纯镜头和事件切分、300 条批量测试仍未执行。当时 Pi3X 只有严格接口适配；2026-10-26 新增独立本地 worker 的三样例轨迹实跑，详见 [单步说明](MANUAL_STAGES.md)。该新增验证不代表完整数据集或飞行真值验收。
