> 历史记录：本文描述 2026-12-15 之前的运行；`source_pose` 与 Pi3/Pi3X 已从当前代码删除，保留内容仅用于追溯。

# 生成视频：五路专项检查怎么启动

## 当前重跑版：证据约束检查（2026-10-29）

[新版 360 条进度和视频](http://192.168.71.182:8145/specialists?batch=rerun)。旧结果仍在 `batch=full`。
本版仍检查同一份 360 条生成视频，不重新生成、不重算轨迹，不扩到其他数据集。

### 这次为什么改

旧版有三处容易误判：远处物体太小却被当成“原来没有”；某一轮报异常就直接合并为异常；模型描述与状态冲突却仍被放行。另有个别输出格式失败：服务端约束了解码，但模型没看到枚举取值，在字段位置反复输出空白。本版把完整字段说明显式写进请求。

### 现在怎么查

1. 首轮按原始 PTS 取约 3 帧/秒，最多 24 帧，送入图片最长边改为 832 像素。
2. 每次仍只查一种问题。五路互不带历史消息；复查只接收对象名称作为定位，不接收上一轮结论。
3. 出现/消失、结构变形两路固定再查一次；其余三路有疑点时复查。复查约 6 帧/秒、最多 48 帧，实际采样时间留在清单里。
4. 要报明确异常，必须同时说明：前后区域看得清、对象或区域对应、实际看到了不合理变化、正常遮挡/入画/透视解释有证据被排除。两次判断一致才列明确异常；分歧或证据不足列待确认。
5. “相机靠近所以才看到”不能作为万能解释。原来存在、从外面飞入、遮挡后显露，都要指出帧中依据。同样，远景看不清也不能证明物体凭空出现。

这仍是同一个模型的两次独立观察，不是两个模型投票。抽帧和模型都可能漏看；工程验收通过不等于筛选准确率达标。已知问题小批只做回归检查，正式精确率/召回率需要另留人工标注测试集，尤其要抽查“未检出”视频。

### 启动、恢复和并发

下面是当前冻结版本，历史版本的启动方式保留在后文。先查状态，正在运行的不要再开一份。密钥仍由环境变量 `PIPELINE_MODEL_API_KEY` 提供，不能写进代码或日志。

```bash
ssh h20-lineage
cd /home/ubuntu/miles-badcase-v6-20261029/app
export PIPELINE_PYTHON=/home/ubuntu/miles-video-curation-v1/venv/bin/python
export PYTHONPATH=.:/home/ubuntu/miles-nav360-validation-20261028/monitor-deps
export BADCASE_ROOT=/diff/workspace/miles-badcase-v6-20261029/Video360_EvidenceReview_v4
export BADCASE_PLAN=/diff/workspace/miles-nav360-audit-v2-20261028/handoff/plan.json
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh status --root "$BADCASE_ROOT"
```

首次准备新批次时指定配置；不能把新配置套在旧输出目录：

```bash
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh prepare --root "$BADCASE_ROOT" --plan "$BADCASE_PLAN" --preset v4
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh run --root "$BADCASE_ROOT" --workers 128 --background
```

最多 128 个在途任务。自动从 16 开始，根据最近请求耗时、超时和限流逐步加并发；遇到排队恶化或限流会降并发。页面显示当前在途数和上限。这是本批请求并发，不能据此宣称共享服务 GPU 满载。

单独跑某一路：`check --lane appearance --workers 128`；只重试失败项再加 `--retry-failed`。全部结束后自动冻结和独立验收，也可手动执行 `publish`、`verify`、`replay-lineage`。

`input.json` 固定输入、模型部署标识、参数与代码摘要；每个 `attempt_*` 保留提示词、响应和耗时；`scheduler.json` 记录实际并发；`verification.json` 重新核对原片、证据帧、两轮回答及血缘。明确异常、待确认、未检出分别导出，原视频不删除，人工复核仍未完成。


## 20 条异常候选的逐条复看（2026-10-29）

[打开复看页面](http://192.168.71.182:8145/specialists?batch=full&audit=1&sample=landing_in_objects_d4a0786cefe7)。
页面把原模型结果和后续复看意见分开展示，原模型状态不改。

- `pipelines/video2data/web/backend/visual_audit.py` 读取批次根目录的 `visual_audit.json`，按样本 ID 和源视频 SHA-256 核对。
- 复看文件记录 `assistant_visual_review`，不写成人工标签，不改变 `training_eligible`。
- 每条记录包含结论、理由、任务问题说明、原帧号、PTS 和证据路径；点证据图可跳回视频。
- 仅复看模型报异常的子集时，只能算候选中的明确命中比例。排除待定后的精确率另列，不能算全批准确率或召回率。
- 新结果放在样本的独立复看目录，原视频、原模型回答、发布包和血缘记录保留。

本次 AI 复看：20 条候选中 1 条明确异常、16 条原报警不成立、3 条待确认。需人工盲看确认，尚不是人工标注评测。
展示代码测试入口：`python -m pytest video2data/tests/test_specialist_visual_review.py`。

## 原实验与运行入口

先看效果：同公司 Wi-Fi 打开 [五路检查](http://192.168.71.182:8140/specialists)。右上角可以切换 6 条先行对照和 360 条整批。选一个任务、点视频，再看下面的五份回答。证据图可以跳回原片时间。

这次只补查画面异常。视频、完整 Caption、Pi3X 轨迹沿用已有发布包；原片不删，旧判断不改，人工复核和训练准入都不自动通过。

## 五路分别干什么

| 参数 | 看什么 | 不能误判成异常的情况 |
|---|---|---|
| `appearance` | 物体无原因出现、消失、复制 | 正常入画、出画、遮挡后出现 |
| `static_drift` | 固定物体相对地面、邻近参照物自行移动 | 相机移动、正常视差、车辆和人的正常运动 |
| `scene_change` | 连续镜头的场景或布局突然被替换 | 正常转弯、遮挡后显露新区域、曝光变化；剪辑切镜单列 |
| `deformation` | 同一物体的结构或部件无原因改变 | 透视、模糊、正常软物体变形 |
| `penetration` | 穿进封闭实体、实体互穿 | 门洞、间隙、尺寸不明、单纯靠得近 |

模型是共享服务 `deepseek-v4.1-flash-1017-h20`。一条请求只问一种异常；同一模型的五次调用，不是五个独立模型投票。模型只看抽帧，短暂异常仍可能没看到。

每条原视频按 PTS 取约 3 帧/秒，最多 24 帧，包含首尾；送给模型的图最长边 512 像素。更长视频会在全段取样，实际间距可能大于 1/3 秒，要以 `prepared.json` 为准。五路共用这组帧，**场景检查直接看原片时间线，不先按镜头切开**。本轮不重跑切片、几何或生成。

## 先进入已部署的运行环境

在电脑终端登录服务器。以下命令都在服务器运行；关闭电脑不影响服务器上已经启动的后台任务。

```bash
ssh h20-lineage
cd /home/ubuntu/miles-nav360-specialists-20261029/app
export PIPELINE_PYTHON=/home/ubuntu/miles-video-curation-v1/venv/bin/python
export PYTHONPATH=.:/home/ubuntu/miles-nav360-validation-20261028/monitor-deps
export BADCASE_ROOT=/diff/workspace/miles-nav360-specialists-20261029/Nav360_五路画面检查_20261029
export BADCASE_PLAN=/diff/workspace/miles-nav360-audit-v2-20261028/handoff/plan.json
```

只有调用模型时才需要密钥。用下面方式输入，内容不显示，不要写进脚本或文档：

```bash
read -r -s -p '模型 API Key: ' PIPELINE_MODEL_API_KEY
export PIPELINE_MODEL_API_KEY
printf '\n'
```

该命令是服务器上的 Bash 用法。密钥只在当前终端及其启动的子进程环境中。已有后台批次不用再启动；先查状态。恢复这批请继续用上面的固定源码目录，改算法或参数要换新输出目录。

## 按阶段单独启动

### 1. 准备输入和原帧

读取已有发布清单、核对源视频哈希、抽取同一组原帧，不调用模型。当前 360 条已经准备好；首次跑新实验时把 `BADCASE_ROOT` 改成新目录。

```bash
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh prepare --root "$BADCASE_ROOT" --plan "$BADCASE_PLAN"
```

试几条：加 `--samples id1,id2`；试前几条：加 `--limit 6`。不能在一个已经冻结的目录里换样本。

### 2. 五路检查

可以选任意一路单独运行。下面每条命令处理该批所有视频的指定类型；已完成且哈希一致的结果会复用。

```bash
# 物体凭空出现 / 消失
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh check --root "$BADCASE_ROOT" --lane appearance --workers 12
# 固定物体漂移
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh check --root "$BADCASE_ROOT" --lane static_drift --workers 12
# 场景突然变化
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh check --root "$BADCASE_ROOT" --lane scene_change --workers 12
# 结构变形
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh check --root "$BADCASE_ROOT" --lane deformation --workers 12
# 实体穿透
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh check --root "$BADCASE_ROOT" --lane penetration --workers 12
```

要五路并行，推荐下面这一条：全批统一限制 **12 个在途请求**，不是每路 12 个。

```bash
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh check --root "$BADCASE_ROOT" --lane all --workers 12
```

不要同时开五个 `--workers 12`，那会变成最多 60 个请求。共享服务还会供其他人使用；本批并发12已实跑，不能据此保证服务端显卡满载。

### 3. 合并结果

只读已保存的五份判断，不重新请求模型。某一路失败、没执行，整条仍标未查完。

```bash
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh merge --root "$BADCASE_ROOT"
```

合并规则：任一路 `clear_anomaly` → 异常清单；没有明确异常但有 `uncertain` → 待看；五路都返回未见异常 → 未检出清单。异常列表是模型建议筛除的候选集合，**不删除原片**。明确异常也要看证据，不能直接当物理真值。

### 4. 冻结发布

要求五路都执行成功。产生新版本及三份清单，不覆盖已有发布包。

```bash
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh publish --root "$BADCASE_ROOT"
```

### 5. 独立验收

重新读原视频、模型原响应和 Marquez。核对每条首/中/尾证据帧、所有摘要、合并分类，以及七个阶段 Run 的输入输出关系。

```bash
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh verify --root "$BADCASE_ROOT"
```

这验证工程记录没错，不验证模型判断100%正确。没有人工标签不能报准确率。

### 6. 失败恢复 / 血缘补发

```bash
# 只重试指定路的失败项，已成功的结果不重算
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh check --root "$BADCASE_ROOT" --lane appearance --workers 12 --retry-failed
# 只补发已保存的事件，不调用模型
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh replay-lineage --root "$BADCASE_ROOT"
```

若终端中断，重新运行相同 `check` 会复用已校验结果；失败记录默认不重试，需显式加 `--retry-failed`。源文件、提示词、参数、模型配置或调用代码变化时禁止复用，另开新目录。

## 一键后台运行

已经完成 prepare 后，下面会依次做五路检查、只重试一次失败项、冻结发布和独立验收。结束状态在文件里，不需要一直盯终端。

```bash
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh run --root "$BADCASE_ROOT" --workers 12 --background
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh status --root "$BADCASE_ROOT"
tail -n 20 "$BADCASE_ROOT/run.log"
```

`complete` 才表示整批执行及工程验收结束。`failed` 时看日志和对应 `attempt_*`，不能拿已有部分结果当全批完成。若只是血缘断连，可补发后再验收，不用重跑模型。

## 文件怎么找

```text
实验输出目录/
├── input.json                  冻结来源、模型配置、参数及代码摘要
├── prepared.json               全批原帧清单
├── samples/<sample_id>/
│   ├── prepared.json           本条抽帧时间、原帧号和哈希
│   ├── frame_*.jpg             原帧证据
│   └── <appearance 等五路>/
│       ├── result.json         本路实际判断、耗时及产物摘要
│       └── attempt_001/        实际 Prompt、原响应、请求回执
├── index.json                  当前进度与合并结果
├── lineage/<阶段>/outbox/      未发送 / 已发送的事件
├── published/review_*/         固定版本：manifest 和三份分类清单
├── execution.json / run.log    进程状态与日志
└── verification.json          独立验收结果
```

网页原回答里看 `response.json`，实际问题里看 `request.json`。回查路线：本次三份清单 → 五路判断 → 共用原帧 → 原来的视频/Caption/轨迹发布包 → 源视频和生成记录。

## 代码放在哪里

| 文件 | 负责什么 |
|---|---|
| `tasks/annotation/vlm_caption/badcase_specialists.py` | 五种 Prompt、实际请求、回答结构与证据校验 |
| `pipelines/video2data/configs/base.yaml`（`tasks.badcase_specialists.presets.v1`） | 抽帧、图像大小、输出 token 上限及检查方向 |
| `workflows/web_video_to_dataset/badcase_specialists.py` | 组织样本、全局并发、缓存与恢复、合并、发布和血缘 |
| `tasks/evaluation/multimodal_consistency/badcase_specialists.py` | 独立读文件和服务验收 |
| `pipelines/video2data/web/backend/specialists.py`、`pipelines/video2data/web/frontend/pages/specialists.html` | 只读结果、视频证据和五路耗时 |
| `pipelines/video2data/scripts/screening/run_badcase_specialists.sh` | 所有阶段共用的启动脚本 |
| `pipelines/video2data/scripts/reports/report_badcase_specialists.py` | 从真实结果统计耗时/分类，生成实验报告 |

前四项路径在 `video2data/` 下。仍放在原架构的标注、工作流、评估和展示层，没有另建一套数据系统。

## 研究依据与本轮实验边界

- [VBench 官方代码](https://github.com/Vchitect/VBench)：分别评估主体一致性、背景一致性、时序闪烁、运动平滑等。支持“分维度检查”的思路，不证明单个 VLM 只能看一种问题。
- [PhyGenBench](https://arxiv.org/abs/2410.05363)：物理规律需要专门评估；VLM 结果仍须与人工判断比较。[代码](https://github.com/OpenGVLab/PhyGenBench)
- [Impossible Videos](https://arxiv.org/abs/2503.14378)：研究视频生成与理解模型面对不可能现象的局限。[项目页](https://showlab.github.io/Impossible-Videos/)
- [T2VWorldBench](https://arxiv.org/abs/2507.18107)：世界知识、时序和因果等问题需要拆开评估；其中较早 Hailuo 版本的结果不能直接当成本地 H3 的错误率。
- [MiniMax-H3 官方仓库](https://github.com/MiniMax-AI/MiniMax-H3)和[Hailuo-02 官方说明](https://www.minimax.io/news/minimax-hailuo-02)：版本和方法来源；没有找到官方完整 bad-case 清单。此处五类是结合公开评测与本批看片反馈整理的检查项。

先行6条是已知案例调试集，提示词还针对木架案例加入了观察提醒，不能当未见数据测试集。相较旧版，本轮同时改变了“单路聚焦提示”和“单路明确异常即可进入异常名单”的合并门槛，不能把改善全归因于并行。全批360条继续复用原数据，没有新下载或重新生成。

## 已跑实验与报告

[飞书调研、实验与启动说明](https://ucno6p0c7gsx.feishu.cn/docx/A4awdobZ6oRWPVxWJoTc3MZwn3b)

2026-10-29 先行6条：30份模型结果、18次原帧重新解码、7个阶段血缘回查均通过，墙钟97.16秒。模型把木架案例列为“物体出现异常”，把旋转案例列为多类异常；其余4条未检出明显物理异常。它们是已知案例调试集，不报告正确率。

整批360条另开目录后台运行，网页读取实际进度，结束后生成独立验收和固定清单。模型服务使用12个并行请求，本机只做读取、编码、记录和合并；未实测服务端GPU占用。

专项、恢复、原有Caption与语义判断等相关测试共67项通过。电脑/手机布局、原视频载入和证据时间跳转已检查；未完成项始终单列。
