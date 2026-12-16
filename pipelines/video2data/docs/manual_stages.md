# 视频线：每一步独立启动

> managed 主链只保留 `register` → `quality` → `analysis` → `vipe` 四个核心阶段，最后用 `export` 导出 sequence 包。`duplicates`、`caption`、`semantic_gate`、`segments`、`publish`、旧 `video_curation` 包、旧九阶段执行/发布链和旧页面均已退出支持；旧 schema 导出包不再兼容，需要重新导出。

保留既有架构，算法位于 `core/stages/`；自动流程与单步流程共用同一组算子。`core/pipeline/manual.py` 只负责校验依赖和选择当前步骤，不另建处理系统。

一次 `step` 只处理指定阶段的整批样本，结束就停。阶段之间通过磁盘清单交接，可以退出进程、换终端，再启动下一步。缺少前置清单时明确报错，不自动补跑、不偷偷调用模型。

## 1. 可独立启动的核心步骤

| 步骤 | 读入 | 实际处理 | 产出 |
|---|---|---|---|
| `register` | 输入文件、哈希、来源清单 | SHA-256 核对、登记副本 | Asset / Episode、来源快照 |
| `quality` | 登记结果、视频 | 全量解码、PTS、OpenCV 清晰度/亮度/帧差 | 逐帧指标、异常区间 |
| `analysis` | 视频、PTS、质量结果 | PySceneDetect 找切镜候选，结合配置划定范围 | 起止帧与时间；不导出切片，事件切分还没做 |
| `vipe`（别名 `trajectory`） | 视频、分析范围 | 固定调用 ViPE | 估计位姿、深度/内参产物或明确的阻塞记录 |

`duplicates`、`caption`、`semantic_gate`、`segments`、`publish` 不再被 `stage_name()` 接受，请求会得到 `unknown_stage`。需要查重时使用外部批次工具；文字描述、语义检查或复核 MP4 不再由当前主链提供。

正式 sequence 包的单文件 HTML 复核（直接打开根 `index.html`）、`verify`、`lineage`、`replay-lineage` 保留独立入口。旧 `trace`、`review`、`publish` 操作已退出；新单步功能适用于 managed 四阶段工作流。

## 2. 操作一次

进入源码目录并使用项目 Python 环境。下面的 `config.json` 是已有输入配置；`RUN_ID` 替换成初始化返回的 UUID。环境和配置的真实绝对路径从进程环境与 `config.json` 读取。

```bash
python -m video2data.core init --config config.json
python -m video2data.core stages --config config.json --run-id RUN_ID
python -m video2data.core step --config config.json --run-id RUN_ID --stage register
python -m video2data.core step --config config.json --run-id RUN_ID --stage quality
python -m video2data.core result --config config.json --run-id RUN_ID --stage quality --sample-id video_xxx
```

接着依次选择 `analysis`、`vipe`，每次只启动一个。`init` 只冻结配置、代码和来源，并落盘根 Run 开始事件，不运行处理算子。只想看结果时用 `stages` / `result`，这两个操作不生成事件、不调用模型。`result` 展示记录，`stages` 额外核验产物哈希。

`vipe` 需要 GPU，权重、版本和显存预检不满足时会记录 `blocked`，而不是伪造成功。CPU 模式可以完成前三个核心阶段。

已有框架 profile 也支持：

```bash
python -m video2data.core.profiles step --profile video-profile.yaml --run-id RUN_ID --stage quality
```

配置迁移：`common.qwen`、`common.run.annotation_workers`、`phash_distance` 和 `tasks` 已退出；带这些字段的 YAML 或显式 runtime JSON 会在创建 Run 前报 `removed_config_field: <path>`，请删除字段后新建 Run。

单步执行完 `vipe` 后，用 `export_managed_dataset.py export` 生成 sequence 包，或由 `run_video_dataset.py` 自动完成运行与导出。`export` 从当前阶段产物与 `reports/sequence_verification.json` 校验，不依赖旧 `publication.json`；managed 主链没有 `publish` 单步。

## 3. 查看结果与导出包

当前 Run 不再提供 `/manual`、`/lineage` 等网页中间查看入口；使用 `stages` / `result` 命令行读取阶段状态与结果，或运行 `verify` 查看当前 Run 的独立验收。`export` 生成的正式 sequence 包根目录包含：

- `index.html`：单文件离线复核页，内嵌阶段报告、缩略图、轨迹摘要、本地复核意见，以及输入/输出数据集与阶段的离线血缘和 Marquez 风格关系图；
- `lineage.json`：与页面一致的机器可读血缘快照，参与 `manifest.json` 文件清单和独立验收。

页面不发起任何外部请求，不需要本地服务；血缘不依赖在线 Marquez 服务。未执行/失败/阻塞阶段按原记录显示，不伪造成功连线。

每一步留在 `root/runs/RUN_ID/`：

```text
config.json + identity.json          固定输入、参数、代码身份
stages/quality.json                  阶段结果和产物哈希
stages/quality.state.json            状态、独立 Run、输入输出 Dataset
checkpoint/<sample>/quality.json     样本级恢复记录
artifacts/<sample>/quality/<attempt> 实际文件，各尝试隔离
timing/spans.jsonl                   单步、算子、样本与内部操作耗时
outbox/                             已落盘的血缘事件，失败可独立补发
```

## 4. 重试和换参数

- 同一命令重复运行：哈希、输入、代码和配置相同且结果有效时直接复用，不再次调用模型。
- 当前阶段失败：再运行这一步，只重算失败/损坏项；之前成功阶段不执行。
- 上游清单被改动：下游拒绝执行，不自动修复上游。
- 下游已有结果后再改变上游，或者更换参数、Prompt、模型、输入或代码：新建 Run，避免悄悄让旧结果失效。
- 血缘断连：产物保留，使用 `replay-lineage` 补发，不重跑模型。
- 同一 Run 同时启动两个步骤会被文件锁拒绝；这是单机持久化控制，不是分布式调度。

`阶段已执行` 不代表所有样本合格。部分样本失败可以被后续步骤继续记录和隔离；`stages` / `result` 列出样本执行状态。CPU 模式缺 GPU、未执行、未人工复核均不冒充通过；训练准入仍关闭。

## 5. 历史记录

本文件此前记录了 2026-10-26 的 CPU / GPU 实跑、DeepSeek 标注、语义检查、切分、发布和 Pi3X 实验。这些结果属于旧 `video_curation` 9 阶段链路的历史记录，已被新的 sequence-only managed 主链取代，不再按当前代码重跑。历史 Run、发布物和血缘记录保持只读，不原地改写。
