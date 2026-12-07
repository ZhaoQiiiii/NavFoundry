# 生成视频异常筛查：自动局部证据对照

目标是找出可复核的画面异常，先检查哪里失效，再决定是否跑360条。
原指令、对象是否无关、初始图像要求均不参与判断。模糊、鱼眼和抖动单列。

```mermaid
flowchart LR
 V[同一360条源视频及哈希] --> S[冻结20开发 / 40留出]
 S --> L[Qwen自动定位对象、部件、接触点、参照]
 L --> R[固定区域裁剪 + 原画面]
 L --> T[Shi-Tomasi → LK双向跟踪 → 局部平面RANSAC]
 V --> A[A 原提示 / 原画面]
 R --> B[B 原提示 / 加局部画面]
 R --> C[C 与B相同 / 加跟踪数值]
 T --> C
 R --> D[D 与B相同 / 改成事实先行提示]
 A --> Q[候选并集 / 原回答 / 失败原因]
 B --> Q
 C --> Q
 D --> Q
 Q --> H[人工先盲看，再核对四组]
 H --> G[开发选组 → 留出验收 → 达标才全量]
```

## 各模块做什么

| 模块 | 输入 | 处理 | 输出与限制 |
|---|---|---|---|
| `workflows/web_video_to_dataset/local_screening.py` | 原360条清单、历史版本身份、原人标 | 哈希核对，固定种子42分组，四组编排、恢复、outbox | 20开发、40留出；原人标只用于取样，不送入模型 |
| `tasks/annotation/vlm_caption/local_screening.py` | 8张全片概览定位帧 | Qwen3.8自动列最多3个物体、部件、接触点与附近平面参照 | 定位JSON、每帧坐标、原回答；物体框无效算失败，参照框无效单独标记不能跟踪。定位允许8192输出token，筛查仍固定3600 |
| `tasks/processing/filter/local_evidence.py` | 原视频、PTS、自动定位 | 逐帧解码；当前窗口及两端相邻锚点框/参照框求并集、扩大15%，窗口内固定；各对象独立图像，最长边832像素 | 原帧、固定局部放大、原帧号/时间/哈希。概览定位可能遗漏短暂物体，不能声称无遗漏 |
| 同上，跟踪部分 | 可见接触点及模型认为同平面的参照 | Shi-Tomasi最多120点；LK金字塔；前后误差<1.5px；RANSAC至少8点、内点比例≥0.7、中位误差≤1.5px | 逐帧残差、有效比例、可播放叠加图。平面假设来自模型，未经3D标定，残差不自动判异常 |
| 模型筛查 | 同一全片概览和全覆盖连续帧窗口 | 两种检查上下文：出现/消失；运动/结构。沿用当前路数，五类物理现象分别输出 | A/B/C提示和Schema一致；D只换提示。B/C/D额外裁剪，C额外跟踪 |
| `tasks/evaluation/dataset_statistics/local_screening.py` | 四组回答、独立人工记录 | 任一路具体疑点进入队列；分组算召回、误报、候选确认比例，记录失效归因 | 不把历史宽泛人标或AI复看填成人工真值 |
| `pipelines/video2data/web/frontend/pages/local_evidence.html` | 原视频和实验结果 | 默认收起模型结果；视频→局部→跟踪→原回答→人工记录 | 追加记录，不改旧结果。保存“是否已展开模型结果”以识别盲看 |

统一入口出现上下文限制后，四组采用同一分包：连续窗口最多16张原帧，最长2秒、重叠最多0.5秒（窗口较短时重叠半个窗口），每帧至少被一个窗口覆盖；不导出新切片。
同一组全局与局部图对应同一帧。每个局部图单独传入，不使用缩小后的拼图。局部传输JPEG质量80、最长边832，原画面仍沿用质量90；这项固定编码对B/C/D完全相同。先探测图片最多的一次请求，接口413会阻塞批次，不只对B/C/D少抽帧；本轮四组统一16原帧/最多64图片的预算，连续覆盖无丢帧。全片定位预览拼图只供人查看，不作为四组模型的局部输入。局部区域可能过大而缺少实际放大收益，页面直接展示，不掩盖。
H264跟踪预览不改变模型输入；每帧位置仍以原PTS为准。

## 冻结与恢复

- A使用原提示和原画面，但同B/C/D统一为16帧分包，**不是早期DeepSeek V3，也不是历史48帧窗口的逐请求复用**。只有原提示、模型配置、参数、原帧号/PTS/图片哈希全部相同时才沿用既有回答，标注“沿用”，本轮调用耗时为0；否则重新调用。
- 每次请求保存实际Prompt、原帧和裁剪哈希、模型配置、原响应、解析结果与耗时。代码摘要覆盖调用模块与依赖模块；运行冻结快照。
- 成功记录复核哈希后复用；失败调用保留各次attempt。控制器每阶段最多两轮，只重试未成功项。不会为“直到回答异常”而反复调用。
- 模型未输出、定位失败、跟踪无效、人工未确认是不同状态。B/C/D无定位区域时阻塞；A仍能检查原画面。
- 每个真实阶段发OpenLineage START和COMPLETE/FAIL。事件先写outbox；末尾补发并回查指定Run的输入输出。文件成功与血缘交付分开。
- 原文件、历史发布物、旧实验不修改。人工确认剔除只改变后续可用清单，不删原视频。

## 手动启动

在仓库根目录运行，`PIPELINE_PYTHON`指向已安装项目依赖及OpenCV的Python。`ROOT`必须是新实验目录。
运行环境使用 `video2data/requirements.txt` 的CPU依赖；另需系统可执行的 `ffmpeg`、`ffprobe`，以及可用H264编码器。本地负责解码、裁剪和跟踪，视觉推理调用已授权的MaaS接口，本轮不加载本地GPU模型。
Key由隐藏输入或已有环境提供，不放脚本、命令行参数或配置文件。

```bash
export PIPELINE_PYTHON=/path/to/venv/bin/python
ROOT=/path/to/Video360_LocalEvidence_ABCD

# 固定源文件、20/40划分。baseline为上一轮360输入/原帧清单。
bash pipelines/video2data/scripts/screening/run_local_screening.sh prepare --root "$ROOT" \
  --baseline /path/to/Video360_FeedbackPhysical \
  --viewer /path/to/Video360_FeedbackReview \
  --human-html /path/to/feedback-visualization.html \
  --previous /path/to/Feedback18_Diagnosis/experiment

# 独立启动：定位 → 局部和跟踪 → 四组调用
bash pipelines/video2data/scripts/screening/run_local_screening.sh localize --root "$ROOT" --workers 8 --ask-key
bash pipelines/video2data/scripts/screening/run_local_screening.sh evidence --root "$ROOT" --workers 2
bash pipelines/video2data/scripts/screening/run_local_screening.sh screen --root "$ROOT" --workers 8 --ask-key

# 或有限重试控制器：只处理开发集，不自动过人工门槛。
"$PIPELINE_PYTHON" pipelines/video2data/scripts/screening/local_screening_controller.py --root "$ROOT" --workers 8 --ask-key

bash pipelines/video2data/scripts/screening/run_local_screening.sh report --root "$ROOT"
bash pipelines/video2data/scripts/screening/run_local_screening.sh verify --root "$ROOT"
bash pipelines/video2data/scripts/screening/run_local_screening.sh replay-lineage --root "$ROOT"

# 复核页面：将pipelines/video2data/web/frontend/pages/local_evidence.html复制到已有报告根目录。
PYTHONPATH=pipelines "$PIPELINE_PYTHON" -m video2data.web.backend.static_server --root /path/to/report \
  --review-root "$ROOT" --host 127.0.0.1 --port 8147
```

打开`/local_evidence.html`。同WiFi展示时host使用本机公司内网IP；这是内网复核工具，不提供公共互联网身份认证。
耗时是每组实际调用累积时间，并发时不能当批次墙钟时间；阶段墙钟时间另存`execution.json`和`runs/`。

## 人工确认后再往下跑

页面保存：结论、对象、问题类型、起止秒数、理由和复核人。对比后补充定位错误、没观察到、解释错误、后处理改变判断、证据不足等归因。
不要把“移动了”自动等同于生成异常；正常开门、车驶过、遮挡入画仍可标正常。

开发集标签补全并达到召回80%、正常误报≤25%，才允许固定选组。选择后40条留出只跑这组，分别报告历史疑点与其余样本。
全量门槛还要求留出至少10条确认异常和20条确认正常；不足时只报告命中数，不宣称达标。这是可检查的保守样本量规则，不是统计学保证。

```bash
# 例如最终选B；必须以实际人工对照结果决定。
bash pipelines/video2data/scripts/screening/run_local_screening.sh promote --root "$ROOT" --arms B
bash pipelines/video2data/scripts/screening/run_local_screening.sh localize --root "$ROOT" --cohort holdout --arms B --ask-key
bash pipelines/video2data/scripts/screening/run_local_screening.sh evidence --root "$ROOT" --cohort holdout --arms B
bash pipelines/video2data/scripts/screening/run_local_screening.sh screen --root "$ROOT" --cohort holdout --arms B --ask-key
# 留出人工标签及验收通过后，才允许同样命令 --cohort full --arms B。
```

若局部定位准确、连续证据清楚仍反复观察错误，再另建冻结对照，使用同证据和提示比较已授权Qwen3.6。当前没有自动更换模型，未把它标为已执行。

## 交付边界

`verification.json`检查文件、帧映射、请求分组和原回答；`lineage_delivery.json`检查血缘；人工指标在`index.json`。三者不能互相替代。
执行是否完成，以该实验目录的实际记录为准。源码、测试通过不等于模型准确率达标。

人工确认后单独导出处置清单：

```bash
"$PIPELINE_PYTHON" -m video2data.tasks.evaluation.dataset_statistics.local_review_export --root "$ROOT"
```

相同复核状态导出同一摘要版本；新复核记录导出新版本。仅人工确认为正常的样本进入可用清单，人工确认异常进入排除清单，其余保持待确认，训练准入关闭。

工程修复可用`prepare --reuse-root /path/to/previous_experiment`：先核对360条源身份和20/40划分，再逐调用核对Prompt、模型、参数、帧/裁剪哈希和跟踪记录。只复用完全相同且原回答能独立解析的成功调用，原来源和耗时保留。切换局部图格式会重跑B/C/D，不把旧拼图回答套上新界面。

传输约束的实测：48原帧加3对象局部图共192图片，JPEG90约19MiB时被413拒绝；局部JPEG80约13.9MiB的一次调用成功，但同样结构又遇到上下文超限。因此正式四组统一16原帧分包，保留全片概览。两次失败及成功探测原回答保存在实验目录，不作为最终四组结论。

独立检查（重新读原视频首/中/尾帧、ffprobe PTS、原模型回复及各组服务指纹）：

```bash
"$PIPELINE_PYTHON" -m video2data.tasks.evaluation.dataset_statistics.local_execution_audit --root "$ROOT"
```

统一入口已观察到多个vLLM运行指纹。本轮固定模型别名、请求参数和证据格式，但服务未提供权重一致性证明，因此报告会保留各组实例分布，不把所有差异单独归因于Prompt。

留出及全量运行后，独立验收需显式指定范围与已选组，例如 `--cohort holdout --arms B` 或 `--cohort full --arms B`。分别保存独立报告，不拿20条开发验收代替40/360条验收。
