# 同一批视频：Caption 与异常检查对照

这次固定原来的 360 条内部生成视频。旧五路检查和正在运行的证据复查均保留。
新增的是同事 Lingbot 工具中“单段英文、按先后顺序、带时间范围”的 Caption 风格，
使用同一个已授权 DeepSeek1017 服务，不声称复现同事的 Qwen 模型效果。

## 文件在哪里

- 算子：`video2data/tasks/annotation/vlm_caption/lingbot_caption.py`
- 同事模板及来源摘要：该目录的 `prompts/lingbot_colleague_reference.*`
- 编排：`video2data/workflows/web_video_to_dataset/caption_comparison.py`
- 只读页面：`pipelines/video2data/web/backend/annotation_comparison.py`、`pipelines/video2data/web/frontend/pages/annotation_comparison.html`
- 启动：`pipelines/video2data/scripts/screening/run_caption_comparison.sh`

所有流程属于现有 annotation / workflows / review，原先的七类职责和主处理顺序不变。

## 输入与输出

输入是已冻结的 `input.json`、原视频 SHA-256、生成指令、完整 PTS 以及新版筛查的证据帧。
本轮复用新版的全范围抽帧，保留首尾；不使用“前 33 帧统一标成 5 秒”。
输出为新 Caption、实际 Prompt、原回复、调用记录、耗时、错误原因和来源映射。
同事的原始模板单独保存，实际适配版本明确记录。

页面并排显示历史中文 Caption 与新英文 Caption。历史描述使用过不同抽帧与上下文，
因此这是标注方案对照，不是只有 Prompt 一个变量的严格 A/B。

## 如何定位效果下降

1. 旧版最终判断。
2. 新版每轮模型的原判断：是否至少一轮报异常。
3. 新版经过证据条件和“两轮一致”规则后的结果。

如果第 2 项报过问题、第 3 项变为待确认，说明合并规则起了作用；不能直接归因于 Prompt。
如果两轮都没看到已确认问题，才继续查输入帧覆盖、分辨率、提示和模型理解。
新旧所有疑点均保留在对照页，不改已冻结的原结果。

## 手动启动

在服务器的冻结代码目录执行；密钥仅从已有环境变量 `PIPELINE_MODEL_API_KEY` 读取。

```sh
export PIPELINE_PYTHON=/home/ubuntu/miles-video-curation-v1/venv/bin/python
ROOT=/diff/workspace/miles-caption-comparison-20261029/Video360_Caption_Comparison
SOURCE=/diff/workspace/miles-badcase-v6-20261029/Video360_EvidenceReview_v4
OLD=/diff/workspace/miles-badcase-v3-20261029/batch360
bash pipelines/video2data/scripts/screening/run_caption_comparison.sh prepare --root "$ROOT" --source "$SOURCE" --old "$OLD"
bash pipelines/video2data/scripts/screening/run_caption_comparison.sh run --root "$ROOT" --workers 8 --wait-screening
bash pipelines/video2data/scripts/screening/run_caption_comparison.sh summarize --root "$ROOT"
bash pipelines/video2data/scripts/screening/run_caption_comparison.sh verify --root "$ROOT"
bash pipelines/video2data/scripts/screening/run_caption_comparison.sh replay --root "$ROOT"
```

`--wait-screening` 等正在运行的证据复查完成后再批量调用，避免两个批次把同一服务的队列挤到超时。
进程锁阻止重复启动，成功项校验后复用；失败项保留旧尝试，最多再重试一遍。
等待过程不调用模型。筛查批次正常结束或明确失败退出后，Caption 可独立运行；
筛查失败仍单独保留，不算两条实验都完成。进程意外消失而状态未结束时会明确阻塞。

## 完成边界

360 份描述真实返回、原回复与文件校验通过、指定血缘 Run 可查，才算这条 Caption 实验完成。
对照页里的“异常候选”不等于人工确认。未取得人工标签时不输出准确率、召回率，
也不把异常数量减少写成模型效果提高。

## 全部 360 条如何比较

旧版是完整的 18 类任务、每类 20 条，不是只检查列表里那 20 条异常。
对照先核对两个版本全部样本的 ID 和源视频 SHA-256。未跑、失败和待确认分别保留。

评估算子在 `tasks/evaluation/dataset_statistics/screening_comparison.py`。
它统计同一原回答经过三个步骤的变化：任一轮报异常、通过证据条件、最终合并。
只对两版均完成的样本做判断变化统计，不把新版本尚未返回的样本算漏检。
这是规则影响分析，不是只改 Prompt 的实验，也不重写原来的判断。

```sh
export PIPELINE_PYTHON=/home/ubuntu/miles-video-curation-v1/venv/bin/python
bash pipelines/video2data/scripts/reports/evaluate_screening_versions.sh \
  --root /diff/workspace/miles-caption-comparison-20261029/Video360_Caption_Comparison \
  --output /diff/workspace/miles-screening-evaluation-20261029
```

输出 `evaluation.json` 和 360 条的 `manual_labels.template.json`。
人工物理异常标签与任务是否完成分开填。AI 复看和已有模型判断不能填成人工真值。
有同一源文件的人工标签后，用 `--labels 文件路径` 统计：异常精确率、确认异常的召回、
加上待复核的候选召回、明确判定覆盖率。每项只针对已标样本，不外推全量准确率。

后续迭代每次固定输入帧、模型和合并规则，只改一个因素。先回归木架、环绕盒子、
首帧已有无人机等已讨论案例，再看其他任务的正常对照，避免只为某一条视频调过头。
用已复看的案例调整后，还要在未参与调整的样本上复核。是否接受新版本，应看漏检、
误报和人工复核量的变化，不以异常数量变少为目标；本轮标签尚不完整，不能宣称已达标。

## 历史人标附件的对照

`human_feedback_comparison.py` 单独读取反馈 HTML 中的 JSON，并与统计 JSON 核对。
不执行 HTML 脚本、不改原标签、不调用模型。按 `sample_id` 和原视频文件名关联；
人标附件没有完整视频哈希，这一点保留在报告中。两版模型之间仍核对完整 SHA-256。

```sh
bash pipelines/video2data/scripts/feedback/compare_human_feedback.sh \
  --feedback /path/to/feedback-visualization.html \
  --statistics /path/to/feedback-statistics.json \
  --old /path/to/old/index.json --new /path/to/new/index.json \
  --output /path/to/human_comparison.json
```

去掉 `instruction_not_followed` 原因；混合标签保留其他问题。
仅指令不符、问题原因空白均不当正常负例；人工 `ok` 才进入正常组。
统计“问题视频是否入选”，并单列待确认、未完成和标签分歧。
无关无人机、初始图像不对不能强行改成物理异常标签；选中同一视频也不等于原因说对。
木架等后来发现的问题与旧人标有冲突时，保留双方记录，等待重新复核。

工作台配置 `human_feedback_comparison` 为结果 JSON 路径，即可在 `/comparison`
并排查看历史人标、旧/新模型结果和视频。上线前核对报告与当前 360 条源哈希一致。
该历史标签用于本次诊断；后续拿它调参时，不再把它当作未见过的独立测试集。

逐条看片使用 `/comparison?view=human`：默认只取去掉指令原因后的人标问题，
按原反馈顺序排列，可按问题类别筛选，支持上一条/下一条、慢放和半秒定位。
模型结果默认折叠，每次换片重新折叠；页面不自动保存人工结论，不改原标签。
