# 矿下 ROS bag → BEV 检查产物 → OpenLineage

本分支接入现有 `BaseWorkflow` / `BaseTask`。
Ray 只负责 CPU 分块调度；检查算子和 Marquez 解耦。不是训练产线，不接 TOS。

第一次使用请先看[逐步使用教程](TUTORIAL.zh-CN.md)：从当前 Marquez 页面开始，逐帧查来源，再到手动运行、断点恢复和排错。

视频数据集的 sequence 交付（来源级目录、报告与复核）见
[`pipelines/video2data/handbook/DATASET_FILE_MANAGEMENT.md`](handbook/DATASET_FILE_MANAGEMENT.md)；
实现位于 `tasks/alignment/camera_pose_estimate/prediction_contract.py`、
`tasks/segmentation/sequence_clips.py`、`tasks/conversion/dataset_export/sequence_*.py`、
`tasks/evaluation/dataset_statistics/{managed_reports,source_reports}.py`、
`managed_publication.py` 和 `pipelines/video2data/web/backend/dataset_review.py`。

## 本次交付记录（2026-10-13）

- 演示运行：`257ccd9d-b75e-43c2-ad12-eecda590154a`，批次 `mine-0125-delivery-20261013`。
- 48 帧、两个分块；60 个清单内文件；原文件和发布物哈希、逐帧来源、指定 Run 血缘均通过独立核查；待发送事件为 0。
- 51 项自动化测试通过；真实 bag / Marquez 故障验收 10 项通过；四项服务重启后仍可回查。
- Marquez 官方网页已实测三节点关系、作业详情和历史记录；检查页实测视频与逐帧滑块联动。
- 验收记录在服务器 `/diff/workspace/miles-drone-lineage-repro/acceptance/`；本次独立核查在 `runs/257ccd9d-b75e-43c2-ad12-eecda590154a/reports/verification.json`。
- 所有数据仍是 `review` 用途，`training_eligible=false`；未完成训练准入、RGB/ROS 同步和 TOS 接入。

## 服务器与目录

- 当前服务器：`h20-lineage`，`ubuntu@1.13.198.68`。旧 H20 不再作为部署目标。
- 程序和 Python 环境：`/home/ubuntu/miles-drone-lineage-repro`。
- PostgreSQL：`/home/ubuntu/miles-drone-lineage-repro/state/postgres`，服务器本地 ext4。
- 原始副本：`/diff/workspace/miles-drone-lineage-inputs/mine_0125.bag.zip`，只读。
- 新产物、checkpoint、事件：`/diff/workspace/miles-drone-lineage-repro`。
- `/diff` 挂载来源必须为 `10.0.0.2:/t4jijlyd/`；配置检查不通过就停止。
- Compose 项目独立命名 `miles-drone-lineage-repro`。不要操作其他项目。

```text
数据目录/
  cache/extracted/<archive_sha256>/    ZIP 解压缓存与校验记录
  runs/<UUID>/
    config.json                       本次配置
    code_bundle.zip / code_manifest.json
    state.json                        处理、发布、血缘分别记录
    checkpoint/prepare/               选中的点云与统一投影中心
    checkpoint/chunk_0000/             第一块数组、图片及校验清单
    checkpoint/chunk_0001/             第二块
    events/                           原始 OpenLineage 事件
    outbox/pending/ / outbox/sent/       待发送和已发送事件，权限 0600
    reports/verification.json          独立验收结果
  published/<UUID>/                   固定发布，不原地覆盖
    asset_manifest.json / episode_manifest.json / dataset_manifest.json
    bev.npz / geometry.json / frames/ / preview.mp4
    frame_mapping.jsonl / items.jsonl
    quality_report.json / resource_report.json / run_report.json
    code_bundle.zip / code_manifest.json
```

## 启动与查看

在 Mac 终端保持隧道运行：

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:13000:127.0.0.1:13000 \
  -L 127.0.0.1:15000:127.0.0.1:15000 \
  -L 127.0.0.1:8097:127.0.0.1:8097 h20-lineage
```

- 检查产物与逐帧来源：<http://127.0.0.1:8097/>
- Marquez：<http://127.0.0.1:13000/>
- Marquez API：<http://127.0.0.1:15000/api/v1/namespaces>

这些是本机隧道地址，不能直接发给其他人的电脑访问。服务器管理端口只绑定回环地址。
检查页面的帧滑块和视频联动，但这是 BEV 预览的播放时间，不是 RGB/ROS 同步。
纳秒时间戳按字符串显示，避免浏览器浮点数丢失精度。

服务器服务管理：

```bash
cd /home/ubuntu/miles-drone-lineage-repro
venv/bin/python -m video2data.deploy.setup --state-dir /home/ubuntu/miles-drone-lineage-repro/state
# 首次部署才需要准备官方网页文件；当前服务器已经准备好，不重复执行。
# 在可访问 Docker Hub 的机器运行 fetch_web，再将整个输出目录复制到下面的位置。
# venv/bin/python -m video2data.deploy.fetch_web --output state/marquez-web
# chmod -R a+rX /home/ubuntu/miles-drone-lineage-repro/state/marquez-web/dist
docker compose --env-file state/compose.env -f video2data/deploy/compose.yaml up -d
systemctl --user start drone-lineage-video2data.publication
```

数据库密码由 setup 生成在私有的 `state/compose.env`，不要提交或转发此文件；不要输出完整 `docker inspect` 环境变量。
API 使用 Marquez 0.50.0，数据库使用 PostgreSQL 14。Web 使用官方 Marquez 0.50.0 镜像内未经修改的 `dist`，由 nginx 1.28 容器托管；部署取证记录各镜像 RepoDigest、官方 Web 镜像和构建层摘要、19 个网页文件的哈希。
已验证环境为 Python 3.10.12；`requirements.h20.lock.txt` 保存完整依赖版本。新建独立环境时可按该文件安装，不改已有模型环境。
这是相对最初部署安排的一处调整：服务器已有 Docker 使用网络盘 VFS，官方 Node Web 镜像在每一层重复拷贝大量开发依赖，展开耗时很长。只提取同版官方构建产物即可避开这些依赖；没有改 Marquez 网页逻辑，也没有改全局 Docker 配置。`fetch_web.py` 从镜像配置确认构建层并校验 SHA-256，不从第三方来源获取网页。

## 运行命令

以下命令在程序目录执行。`--config` 可以换成独立配置文件；不要为新实验覆盖旧配置或产物。示例中的 `runtime.local.yaml` 需按实际部署自行准备，仓库不再附带 H20 专用配置。

```bash
# 只读检查原文件、ZIP、bag 容器、Topic、消息数和时间范围
venv/bin/python -m video2data.cli inspect --config runtime.local.yaml

# 新运行：打印 UUID；最多 48 帧、每 10 条点云取 1 帧、两块各 24 帧
venv/bin/python -m video2data.cli run --config runtime.local.yaml --batch-id mine-0125-review

# 恢复非终态运行；UUID 替换成实际值
venv/bin/python -m video2data.cli resume --config runtime.local.yaml --run-id UUID

# 只补发已落盘事件，不重新处理数据
venv/bin/python -m video2data.cli replay-lineage --config runtime.local.yaml --run-id UUID

# 重新打开源文件、数组、视频和 Marquez 指定运行取证
venv/bin/python -m video2data.cli verify --config runtime.local.yaml --run-id UUID
venv/bin/python -m video2data.cli lineage --config runtime.local.yaml --run-id UUID

# 已 FAIL/ABORT 的任务不能复用旧 UUID，重新运行并关联父运行
venv/bin/python -m video2data.cli run --config runtime.local.yaml --parent-run-id UUID
```

`--sample-id episode_...` 可额外核对样例身份。输入源和输出根目录支持本地路径和本地 `file://` URI；`tos://` 明确报未实现（交付目标见下节）。
CLI 退出码：0 为命令成功，1 为输入/执行错误，2 为独立验证未通过或血缘待交付。
`--stop-after-chunks 1` 是故障注入入口，会留下非终态运行，不代表发布成功。

## 交付已发布产物（可选，默认关闭）

交付只复制 `published/<run_id>/` 中已发布的文件，不重新渲染，也不发送新的 OpenLineage 事件。旧运行的处理、发布和血缘终态保持不变，交付结果单独记在 `state.json` 的 `delivery_status` 字段（取值 `incomplete_lineage_pending` / `verifying` / `verification_failed` / `delivered`）。

```bash
# 交付到本地/NAS 目录；前缀必须以 /<run_id>/ 结尾，且目录为空或是本运行未完成的续传
venv/bin/python -m video2data.cli deliver --config runtime.local.yaml \
  --run-id UUID --delivery-uri file:///mnt/nas/drone-review/UUID/

# 独立回读：列举对象，逐个核对大小和实际字节 SHA-256，重建产物树后重跑文件校验
venv/bin/python -m video2data.cli verify-delivery --config runtime.local.yaml \
  --run-id UUID --delivery-uri file:///mnt/nas/drone-review/UUID/
```

也可在配置里设置 `delivery_base_uri: file:///mnt/nas/drone-review/`（以 `/` 结尾），省略 `--delivery-uri`。TOS 配置：`delivery_base_uri: tos://BUCKET/drone-review/`、`tos_endpoint`、`tos_region`；AK/SK 只从环境变量 `TOS_ACCESS_KEY`/`TOS_SECRET_KEY` 读取，不写入配置，并需要安装 `tos` SDK。

边界：

- 目标前缀写入顺序为 `data/`、`schemas/` → `reports/LINEAGE_DELIVERY_AUDIT.json` → `reports/RUN_MANIFEST.json`（完成标记）。写完成标记前会重新读取每个对象的实际字节核对 SHA；只有独立回读通过后才写 `delivered`。
- 上传中断可重新执行 `deliver` 续传；journal 中 run_id、URI、计划摘要任一不一致即拒绝。前缀中存在未知对象或对象内容不符时失败关闭，不覆盖。
- 血缘事件仍待发送时，媒体可先上传，但不写完成标记，退出码为 2；先执行 `replay-lineage` 再重新执行 `deliver`。
- `verify-delivery` 核对远端 RUN_MANIFEST 中的 run_id、namespace、job、输入/输出数据集、code/source SHA 及本地固定的 manifest 摘要，对象 key 中有空组件、`//`、`.`、`..`、反斜杠或绝对路径会直接拒绝。
- `tos://` 后端仅有代码实现和替身测试，没有真实桶验收。Marquez 中的血缘仍是本地处理运行，交付副本没有注册为新的 lineage 输出节点。

## 读取结果

1. 在检查页面选运行、拖到某帧，查看 Asset、Episode、Topic、消息序号、record/header 纳秒时间戳。
2. `asset_manifest.json` 给出原文件 URI、SHA-256、大小，以及 ZIP → bag 关系。
3. `run_report.json` 给出本次参数、代码摘要、父运行、依赖版本和执行阶段。
4. `dataset_manifest.json` 固定文件清单和哈希；数值数据从 `bev.npz` 读取，不能用视频像素还原距离。
5. Marquez 选择 `wfzf_mine_review_v1` 命名空间和 `mine_rosbag_to_review` 作业；指定 Run 查看输入/输出版本及 Facet。历史输出会保留，不要求全库只有三个节点。

Marquez 0.50 的默认血缘图展示作业的最新关系，不是任意历史运行的图快照。历史核查使用指定 Run 和 Dataset Version 接口，核对输出版本的 `createdByRun`、Manifest URI 及哈希，不能拿最新图反证历史运行缺失。

```python
import numpy as np
with np.load("bev.npz", allow_pickle=False) as data:
    count = data["count"]          # [N, 256, 256], uint32
    low = data["min_height"]      # 原坐标 Z，不是离地高度；空格为 NaN
    high = data["max_height"]
    valid = data["valid_mask"]     # 有点的网格；无点不代表 free
    record_ns = data["record_ns"]
    header_ns = data["header_ns"]
```

预览固定 10 FPS。投影中心由首个抽样点云统一确定，覆盖 40 个原始坐标单位。
没有机体坐标转换、去畸变、历史点龄估计或因果性确认，所有产物保持 `training_eligible=false`。
Alignment、Segmentation、Annotation 配置入口保留为 false；设为 true 会明确拒绝，不执行空算子。
Segment Schema 仅预留，不生成任务或动作片段。

历史 bag 的个别自定义消息定义与声明哈希可能不一致。容器仍全消息遍历，并逐 Topic 记录定义状态；
本算子只按标准 ROS1 PointCloud2 哈希验证并解码点云。其他消息不做语义解码，不据此声称动作/任务数据已通过。

## 恢复与排错

- **处理成功，血缘 pending**：保留发布物；检查 API 服务后执行 `replay-lineage`。不要重新渲染。
- **进程退出但状态 running**：先确认对应进程已经退出，再 `resume`。有效分块校验后复用，缺失或损坏分块重算。
- **参数、输入、代码变更**：新建 Run；旧 checkpoint 不能复用。代码压缩包保存在每次发布中。
- **损坏 bag / 缺 Topic / 非法点云布局**：输出 `is_valid=false` 及结构化原因，并发 FAIL；不发布 Dataset。
- **哈希与原文件不符**：停止处理，查文件是否仍在写入或传输；不要修改期望哈希来跳过问题。
- **FFmpeg 编码失败**：确认有 `libx264` 编码器。H20 系统 FFmpeg 已验证支持；部分 Mac 精简版不支持。
- **查看日志**：`journalctl --user -u drone-lineage-video2data.publication`；Compose 用 `logs --tail 100 api`。不要展示私有 env 文件。

## 验证

```bash
# 真实 Ray + 合成 ROS bag 的边界/故障测试，包含旧 video_id 的兼容性
RUN_RAY_TEST=1 PYTHONPATH=. venv/bin/python -m pytest video2data/tests/test_drone_lineage.py video2data/tests/test_layout.py video2data/tests/test_data_loader.py video2data/tests/test_data_saver.py -q

# 真实 0125 bag + 真实 Marquez；会短暂停止、重启本项目的 API/数据库
venv/bin/python -m video2data.deploy.acceptance \
  --config runtime.local.yaml \
  --env-file state/compose.env \
  --report /diff/workspace/miles-drone-lineage-repro/acceptance/real_acceptance.json

venv/bin/python -m video2data.deploy.environment \
  --output /diff/workspace/miles-drone-lineage-repro/acceptance/deployment_environment.json
```

验收脚本逐项落盘：真实运行、串行/并行一致、硬退出恢复、服务断连补发、事件重复、参数新版本、服务重启持久化、原文件不变。
另外验证独立测试命名空间，以及全部历史 Run 和 Dataset Version 的回查，共 10 项。`wfzf_service_smoke` 下是服务测试，不计入业务数据。
单元测试中的 HTTP 接收器只是协议测试替身，不能替代真实 Marquez 验收。
仓库部分旧 `test_base_workflow.py` 测试硬编码了未提供的 `/manifold-obs/.../teat.json`，不纳入“已通过”的结论。

参考：[Marquez 0.50.0](https://github.com/MarquezProject/marquez/tree/0.50.0)、[OpenLineage 对象模型](https://openlineage.io/docs/spec/object-model/)、[Ray](https://docs.ray.io/en/latest/)。
杜军令完整源码未取得，本项目复现技术链路，不声称复现其 normal_light 渲染效果。

## Managed 视频数据集导出（sequence-only）

`zero-foundry`（旧标识 `zerofoundry-managed-dataset-v1` 仍可作为 profile 读取）
把一次批次输出为 `dataset_<id>/{index.html,manifest.json,dataset.json,assets,reports,video_<sha>}`。
包根是全视频冻结总览；每个来源有 `source.json`、`reports/`、`review/` 和自己的
`sequence_<id>/` 连续序列。

- `sequence_data.py` 写出包根的 `video_<sha>/sequence_<id>/`：`depth.npy`
  （float32 米）、`trajectory.npz`（float64 p/q）、`timestamps.npy`（源 PTS）、
  `meta.json`、`record.json`，可选 `rgb.npy`。不生成 `samples.npz`、
  `state_goal`、`goal.json`、`training/` 或 `sequences/` 中间层。
- `sequence_clips.py` 按分析窗口、缺帧、时间断点和模型失败拆连续序列；
  不生成训练窗口。训练预处理属于 ZeroWAM。
- `source_reports.py` 写每来源 summary/stages/evidence 与 `source.json`；根报告只
  保留全输入 summary 和跨视频 duplicates，`sampling=not_executed/deferred_to_zerowam`。
- `dataset_overview.py` 生成冻结的根总览；每个来源复核页引用共享 assets。
- `managed_publication.py` 只追加所属来源的 `review/decisions.jsonl`，不修改冻结文件。
- `sequence_bundle.py` 在 staging 组装并独立校验后整体改名；
  `manifest_validate/sequence_bundle.py` 按布局视图校验 v1/v2 包。

旧的 phase1 训练配置、writer、loader、verifier、schema 与 sample UI 已停止支持：
`data_format: phase1-v1` 在启动工作流前被拒绝，旧根清单由 verify 明确返回
`unsupported_dataset_format`。内部预测缓存 `zerofoundry-phase1-prediction-v1`
保留，可直接纯导出；不从截断的旧归一化深度反推完整值。旧的
sequence-dataset-v1 包仍可读取、校验和复核；历史包不原地搬迁，历史意见不自动
复制到新版本。

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --config pipelines/video2data/configs/base.yaml \
  --video /absolute/one_clip.mp4

# extends 示例：直接继承 base，不需要额外 overlay
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --config pipelines/video2data/configs/example.yaml \
  --video /absolute/one_clip.mp4
```

`pipelines/video2data/configs/base.yaml` 是基础配置，`pipelines/video2data/configs/example.yaml` 通过 `extends: base.yaml` 覆盖机器相关字段；`extends:` 相对声明它的文件解析，每一层的相对路径也按该层目录解析，最终配置写入 `<work_root>/run_config.resolved.json`，所有源文件路径与 SHA-256 写入 `<work_root>/run_config.sources.json`。旧 JSON 入口继续兼容：

```bash
PYTHONPATH=pipelines:. .venv/bin/python pipelines/video2data/scripts/pipeline/run_video_dataset.py \
  --runtime-config /absolute/runtime.local.json \
  --input-dir /absolute/input --work-root /absolute/processing \
  --output-profile zero-foundry \
  --export-config /absolute/sequence_policy.json \
  --output-root /absolute/output
```

ViPE 缩放、多卡与显存检查配置：

- `vipe.inference_long_edge`：managed 批次未设置时默认 512，显式 `0` 关闭缩放，640 可作为质量优先的备选；它只缩放 ViPE 临时推理输入，不改变导出的原始 depth 网格。
- `vipe.gpus`：必须显式列出要使用的物理 GPU（如 `[0, 1]`），不支持 `"auto"`；旧 `vipe.gpu: N` 继续可用，但不能与 `gpus` 同时设置；两者都未设置时默认 `[0]`。
- `vipe.min_free_memory_mb`：每个 worker 需要的最小空闲显存（MiB），默认 4096，显式 `0` 关闭检查；2a100 站点（2×A100-PCIE-40GB）示例 20480。启动任何 ViPE 窗口前会先通过 `nvidia-smi` 检查每个指定 GPU，要求 `free_mb >= min_free_memory_mb * workers_per_gpu`；GPU 不可见、不存在、显存不足或检测失败时分别以 `gpu_not_visible`、`gpu_not_found`、`insufficient_gpu_memory`、`gpu_detection_failed` 快速失败，不跳过 GPU，也不降低 worker 数。
- `vipe.workers_per_gpu`：默认 1、最大 2；多卡只并行分析窗口，不合并不同窗口的坐标系。

导出策略由统一配置的 `export` 段提供，示例见 `pipelines/video2data/configs/base.yaml` 与
`pipelines/video2data/configs/example.yaml`（extends）；完整合同、配置说明与退出码见
[`pipelines/video2data/handbook/DATASET_FILE_MANAGEMENT.md`](handbook/DATASET_FILE_MANAGEMENT.md)。
旧候选包路径和旧复核页保持不变。

### sequence-v1（唯一导出）

`export.data_format` 可省略；省略或写 `sequence-v1` 都只导出序列。新包为
`dataset_<id>/{index.html,manifest.json,dataset.json,assets,reports,video_<sha>}`：
不生成 `samples.npz`、`state_goal` 或 `goal.json`，深度保留原始米制值（不截断
20 米），时间保留源 PTS，位姿为 float64 p/q。公共 reader、纯导出/verify/review
命令、根状态与退出码见 [统一序列数据格式](../../docs/data_sequence_format.md) 和
[ZeroWAM 序列接入交接](../../docs/zerowam_sequence_handoff.md)。
