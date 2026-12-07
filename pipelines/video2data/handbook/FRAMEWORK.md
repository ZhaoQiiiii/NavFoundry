# 无人机数据管线：可运行框架与接入说明

完整职责树与各模块说明见 [当前代码框架](CURRENT_CODE_FRAMEWORK.md)。

需要直接配置 PoC 时，见 [算子规格、切分方式和 case 验证清单](OPERATOR_POC.md)。

这套代码负责把来源不同的数据处理成可检查、可复核、可回查的版本。它不是训练效果证明。
运行结果、质量判断、人工复核、训练准入是四件事。本版本发布用途固定为 review，训练准入关闭。

## 1. 整体结构

```mermaid
flowchart LR
  A[Cap3D 物体描述] --> B[任务规划 / Qwen Prompt]
  B --> C[MiniMax 生成视频]
  D[已有视频 / SpatialVID] --> E[登记与预处理]
  C -->|generation_manifest| E
  E --> F[时间轴 / 源轨迹 / ViPE 或 Pi3]
  F --> G[Qwen 观察与指令比对]
  G --> H[语义冲突检查]
  H --> I[标注后切分]
  I --> J[复核 / 冻结 review 包]
  J --> K[逐帧回查页面]
  E & F & G & H & I & J --> L[OpenLineage 持久化 outbox]
  L --> M[Marquez / PostgreSQL]
  M --> K
  J --> N[本地文件与 Manifest]
  O[ROS bag] --> P[登记 / 点云检查 / BEV]
  P --> L
  P --> N
```

预处理只确定时间异常、镜头边界和分析窗口。模型需要的临时输入不等于最终数据切片；最终 Segment 在标注之后落盘，附对应轨迹、标注和源帧映射。点云是独立分支，不强行套入视频处理顺序。

## 2. 代码入口

```text
video2data/
  common/                    共用机制
    core/                    BaseTask / BaseWorkflow 与算子注册表
    contracts/               TaskContext / TaskResult；状态、版本、输入输出
    inference/gateway.py     共享模型适配、限流、受限重试、调用凭证
    lineage/client.py        事件落盘、重放、指定 Run 回查
    storage/                 原子写、哈希、清单、锁及交付校验
    io/                      JSONL 读写、视频探测与按源帧截取
    utils/                   日志等通用工具
  core/                      旧基类兼容入口（转发到 common/core）
  framework/                 统一入口、配置校验、Asset→Episode→Segment 目录
  configs/                   YAML 配置加载器（配置数据在仓库根目录 configs/）
  tasks/                     实际处理实现，按七类职责存放
    acquisition/             ROS 登记、视频导入
    processing/              完整性、画质、去重、分析窗口
    alignment/               源轨迹、ViPE、Pi3 / Pi3X
    annotation/              Qwen 描述与指令核对
    segmentation/            标注后导出片段
    conversion/              BEV、冻结 review 包
    evaluation/              语义冲突和独立验收
  nav_generation/            生成代码接入；原始交接逻辑的固定源码
  video_curation/            旧导入路径的兼容入口；已迁出上述处理实现
  multisource/               已有数据集的来源适配
  workflows/                 web_video_to_dataset / generated_video_to_review / mine_rosbag_to_dataset
  web/                       页面、展示 API 与复核服务：backend/ 与 frontend/
  deploy/                    Marquez / PG 部署及本任务模型服务生命周期
  handbook/                  操作说明、方法与历史实验报告
  tests/                     运行、恢复、来源映射与故障测试
configs/                     配置数据（仓库根目录）
  base.yaml                  项目维护的默认值：来源、模型与主流程工作流
  example.yaml               参照后派生自己的覆盖 YAML（extends: base.yaml）
review/                      展示数据发布、复核、回查服务与新版本发布
```

注册表直接调用各职责目录里的实现。新增数据源先转换成输入合同，再选择工作流；新增算子在对应职责目录实现并登记，由工作流连接依赖与血缘。尚未实现的动作对齐、安全事件、业务事件切分仍显示未实现。

轨迹通过 `trajectory.backend` 选择 `vipe`、`pi3` 或 `pi3x`。ViPE 调用官方 `pose_only`；Pi3 复用 Demo 的 `infer_traj` worker；Pi3X 使用 `video2data/deploy/models/pi3x_worker.py` 的任务自有回环服务，接口 `/v1/reconstruct`。显式返回解码帧索引，禁止从输出数量猜测帧间隔。内参缺失时输出空值，保留模型原生尺度，不重复应用尺度系数。小批实跑和边界见 [单步教程](MANUAL_STAGES.md)。

Pi3X 的 `local_path` 请求只接受运行目录内文件，或配置 `allowed_inputs` 中路径与 SHA-256 都吻合的原文件。源码逐文件哈希、权重清单、运行环境、抽帧间隔和上限随配置冻结；模型完整加载并严格匹配权重。每个分析窗口独立推理，首尾帧纳入明确索引；不跨窗口拼接或补造缺帧。接口保留模型推理耗时、预处理尺寸与 PyTorch 峰值分配显存，后者不是整机 GPU 占用。模型内部计算几何输出，但本产线只交付相机位姿，不宣称已导出稠密深度产品。

模型方法参考 [Pi3X 官方仓库](https://github.com/yyfz/Pi3)。当前复用已有本地源码与权重，以本地 SHA-256 固定，不声称校验到了官方仓库发布 commit。官方权重标注非商业研究许可；本批仅研究/复核，商业使用须另行确认。

为了读取历史发布物，JSON 中的 `vipe` 阶段键继续兼容使用；每条结果的 `backend`、页面标题和 OpenLineage Job 名写明实际模型。下游统一读取相机位姿、源帧号和 PTS。两种模型是可选后端，不串联估计。

## 3. 每一步做什么

| 模块 | 输入 | 算法 / 处理 | 输出与边界 |
|---|---|---|---|
| 生成接入 | Cap3D CSV、任务配额、seed | Qwen 筛物体、写和检查 Prompt；MiniMax FL2VA + 8 步 LoRA | 视频、实际 Prompt、服务任务 ID、模型和代码版本。意图不是成功证明 |
| 登记 | 文件、来源、预期 SHA-256 | 逐文件核验、只读原件、稳定 ID | Asset / Episode、来源记录 |
| 预处理 | 原视频与 PTS | 全量顺序解码；Laplacian 模糊度、亮度比例、相邻帧差；SHA-256 与 pHash | 分数、异常位置、重复候选；不自动删暗帧 |
| 分析窗口 | 时间轴与图像 | PySceneDetect 镜头候选、时间跳变边界、最长 10 秒窗口 | 尚未正式切片的帧区间 |
| 对齐 | 连续图像或来源 Pose | ViPE pose_only；SpatialVID 源索引映射；旋转、有限值和数量检查 | 估计相机位姿、内参、原帧映射。不是物理速度和真实 Action |
| 标注 | 抽帧、原指令、可用轨迹摘要 | 默认每秒 2 帧、最多 24 帧；先盲描述，再指令比对；证据帧边界与语义冲突规则 | 观察、相符/不符/未知、证据及原始模型响应。未知和冲突进复核 |
| 切分 | 已确定窗口、轨迹、标注 | 标注后转码、保持源帧映射；不跨镜头合轨迹 | Segment 视频、逐帧 JSONL、标注引用 |
| 发布和回查 | 产物、追加式复核记录 | 哈希核验、不可变版本、独立回读 | review 包、统一 catalog、回查入口；未人工确认保持 pending |
| 血缘 | 每阶段真实输入输出和版本 | OpenLineage → outbox → Marquez → PG | 可按实际 Run 回查；断线只补事件，不重新生成或推理 |

本地视频标注目前使用固定权重的 Qwen3.5-9B。文档里提到其他 Qwen 名称不代表已经部署。ViPE 和 Qwen 使用独立环境，不能用旧 WM 的 transformers 约束安装新模型。

Qwen 每次默认最多输出 4096 tokens；只有服务明确返回 `finish_reason=length` 时，才在同一证据上提高到 8192 重试一次。两次请求与原始响应都保留。仍然截断、超时或非法 JSON 时记录失败，不能修补成“相符”。

## 4. 安装与运行

建议 Linux + Python 3.10/3.11；先安装含 libx264 的 FFmpeg。CPU 调度环境：

```bash
python -m venv .venv
.venv/bin/python -m pip install -r video2data/requirements.txt
.venv/bin/python -m video2data.framework operators
```

不要直接安装根 pyproject 的全部依赖来启动 CPU 流程：它包含较重的 CUDA 依赖。
模型环境由各模型官方版本单独准备，实际权重清单和环境锁定随 Run 保存；仓库不含权重或训练视频。

优先使用统一配置：`--config` 指向派生 YAML，`--workflow` 选择 `video_to_review`、`generated_video_to_review` 或 `mine_rosbag_to_review`。配置从 `pipelines/video2data/configs/base.yaml` 继承并按需覆盖；解析后的分支 runtime 固化到 `<root>/framework_configs/<workflow>.json`（视频/生成）或 `.yaml`（ROS），同内容复用、内容不同拒绝覆盖，`resume` 继续使用已冻结文件。

```bash
python -m video2data.framework plan --config pipelines/video2data/configs/example.yaml --workflow video_to_review
python -m video2data.framework inspect --config pipelines/video2data/configs/example.yaml --workflow video_to_review
python -m video2data.framework run --config pipelines/video2data/configs/example.yaml --workflow video_to_review
python -m video2data.framework resume --config pipelines/video2data/configs/example.yaml --workflow video_to_review --run-id UUID
python -m video2data.framework verify --config pipelines/video2data/configs/example.yaml --workflow video_to_review --run-id UUID --require-complete
python -m video2data.framework trace --config pipelines/video2data/configs/example.yaml --workflow video_to_review --run-id UUID --sample-id SAMPLE --frame 0
python -m video2data.framework serve --config pipelines/video2data/configs/example.yaml --workflow video_to_review --run-id UUID --port 18125
```

旧 workflow profile（`schema_version: workflow-profile-1` + `runtime_config`）仍可用：

```bash
python -m video2data.framework plan --profile /absolute/path/video.profile.json
python -m video2data.framework run --profile /absolute/path/video.profile.json
```

plan 展示的是“准备执行”，不是运行记录。inspect 只核对文件。run 新建批次，resume 必须指定原 Run；修改输入、参数或代码后必须新建 Run。新机器需要修改路径并重新核验输入，不能直接照抄服务器路径。

`--require-complete` 用于视频 run / resume / verify：文件、真实模型调用和实时血缘验收全部满足才返回 0。没有这个选项时，命令正常结束不等于完整验收。CPU-only 阶段仍可运行，但不会因此满足完整模型验收。实际批次结果见 [验收记录](VALIDATION.md)。

生成入口使用 generated_video_to_review 配置，支持 prepare / text / generate / curate / run / resume / verify。ROS 入口使用 mine_rosbag_to_review，JSON/YAML 沿用现有 Config。多来源小样本套件仍可用 video2data.unified_cli，不把旧导入记录当成本轮模型结果。

## 5. 共享模型服务

只配置接口白名单、准确的模型名、部署版本和 api_key_env；凭据放环境变量，不进入 JSON、日志或 Git。
显式选择 shared 才向该端点发送样例；本地失败不会自动转云端。

客户端限制并发和请求频率；429 / 503 有界重试，超时且提交状态未知时不盲目重复请求。
每次保留请求 ID、模型名、输入摘要、使用量和耗时，不保存鉴权头。
服务方的优先级、全局配额、八台机器的负载均衡不由本代码假装实现。
共享视觉接口必须先验证图片输入和结构化输出；文本模型不能替代视频标注。
当前适配器有离线协议测试，真实共享端点仍需配置和联调。生成端原适配器暂沿用本地 Qwen，不宣称已经切换到 MaaS。

## 6. 血缘部署

```bash
python -m video2data.deploy.setup --state-dir /absolute/local-disk/lineage-state
python -m video2data.deploy.fetch_web --output /absolute/local-disk/lineage-state/marquez-web
docker compose --env-file /absolute/local-disk/lineage-state/compose.env -f video2data/deploy/compose.yaml up -d
```

PG 必须放服务器本地盘；数据包可在 /diff 等数据盘。回环端口通过 SSH 隧道访问，不开放公网管理口。
已有服务时复用 API 并新建 namespace，不重启、清库或覆盖旧部署。
原始文件和衍生产物不塞进 PG；PG 保存 Marquez 的血缘元数据，帧级明细留在版本清单中。

## 7. 接手时看哪些证据

先看 reports/verification.json，再看 published/<version>/dataset_manifest.json、catalog_manifest.json 和 samples.jsonl。
任选首中尾帧，调用 trace，核对源文件摘要、PTS、Segment、处理参数与代码/模型版本。
再查询该 Run 的 Marquez 输入输出，不只检查 outbox 是否为空。

真实模型运行和结构校验通过，不代表绕行动作无碰撞，也不代表训练集验收通过。
没有实跑的模型、没有人工复核的样本、未对接的 TOS、真实 Action/安全事件和训练都保持明确未完成。

## 8. 源码交接

发布包保留原有代码、测试和必要第三方运行资源，不带嵌套 .git、services.env、权重或业务数据。
nav_t2v_source_20261022.zip 是从原交接包移除上述开发材料后的源码包，未修改保留文件；逐文件摘要及原包摘要在旁边的 provenance 文件中。
旧交接包在原工作区保留，旧 Run 的历史代码快照不变。新源码包必须使用新的 vendor_cache，不能覆盖旧解包目录。
