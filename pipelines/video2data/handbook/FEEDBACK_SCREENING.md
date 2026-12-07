# 按人标分类看各版筛查结果

页面沿用 `feedback-visualization.html` 的布局：任务分布、原因分布、室内外、筛选表和视频弹窗。
人标、早期综合版、早期五路、V3、V6、Qwen 上轮、新实验分别生成同样的页面。
原回复和旧状态不改；点开视频可以跳到证据时间，也能打开同一条在其他版本中的结果。

## 分类与剔除

去掉“不跟随指令”“初始图像不对”。混合标签保留其他原因，仅有排除项的记录不改成正常。
保留目标物体移动、无关无人机、其他物体、突然生成目标、鱼眼、视角穿模、模糊穿模和自由原因。
自由原因必须说明对象、前后变化、参照物和时间；原文仍可回查。

- 看见无人机、门打开、车辆移动，只是观察，不能单独作为物理异常。
- 固定物体异常滑移、实体突然生长或消失、局部形变、穿进实体等，须给前后证据。
- 稳定鱼眼、普通模糊、普通相机抖动单独记录为画质现象，不能直接叫物理违规。
- 明确异常进入 `reject_candidate`；疑点或调用不完整进入 `review`；未检出进入 `keep_candidate`。
- 这些是候选清单，不删除原视频，不自动打开训练准入。

旧路由与新类别不能完全对应；不确定的放入自由原因并保留原路由。页面写“未按此项单独输出”，不把没查过的类别记为通过。

## 模型与工作流

任务配置：`pipelines/video2data/configs/base.yaml` 的 `tasks.feedback_criteria`；wrapper 通过 `--task feedback_criteria` 选择，也可用 `--settings` 指定旧独立配置。
模型：已授权的共享 Qwen3.8-Flash-Next，三路独立请求，分别检查实体、几何运动、光学/时序问题。
沿用上轮 4 FPS（最多 40 帧）及首中尾各 12 张连续原帧，保持首尾、原帧号和 PTS。连续小段外不能声称检查了高频抖动。
原指令、人标标签和其他路回答不进入模型输入。没有“两轮必须一致”的强制合并；字段矛盾保留原回答并转为待确认。
共用原 `visual_criteria` 工作流的冻结、哈希、恢复、outbox 和独立验证。旧批次使用各自冻结代码，新配置写新目录。

解析器把模型在区间字段和证据数组中给出的帧号合并到 `referenced_frames`，原数组不改；帧号必须属于实际输入。
自由原因空着但已有具体 observation 时，直接保留该句并注明来源，不生成新解释。
已有批次可运行 `pipelines/video2data/scripts/feedback/reparse_feedback.sh --root 原批次 --output 独立解析目录`，重新校验源文件、证据帧、请求和原回复哈希。
这一步不调用模型，不能说成新一轮推理。页面另用 `feedback-evidence-selection-v1` 将跨连续小段的异常判断降为待确认；模型原结论仍展示。

## 启动

```bash
# 第一步：冻结全部输入，prepare 不调用模型
PIPELINE_PYTHON=/path/to/python pipelines/video2data/scripts/feedback/run_feedback_screening.sh prepare \
  --root /path/to/new_batch --human /path/to/human_comparison.json --videos /path/to/videos

# 第二步：实际筛查；Key 用隐藏输入或受控环境注入，不写进配置或脚本
PIPELINE_PYTHON=/path/to/python pipelines/video2data/scripts/feedback/run_feedback_screening.sh run --root /path/to/new_batch --workers 16 --ask-key

# 中断后只补失败/缺失项
PIPELINE_PYTHON=/path/to/python pipelines/video2data/scripts/feedback/run_feedback_screening.sh resume --root /path/to/new_batch --workers 8 --ask-key

# 第三步：独立验收与血缘补发；文件验收不等于模型正确
PIPELINE_PYTHON=/path/to/python pipelines/video2data/scripts/feedback/run_feedback_screening.sh verify --root /path/to/new_batch
PIPELINE_PYTHON=/path/to/python pipelines/video2data/scripts/feedback/run_feedback_screening.sh replay-lineage --root /path/to/new_batch

# 第四步：所有版本用同一套页面
PIPELINE_PYTHON=/path/to/python pipelines/video2data/scripts/feedback/build_feedback_review.sh \
  --human-html /path/to/feedback-visualization.html --history /path/to/history_indices \
  --qwen /path/to/previous_qwen_batch --new /path/to/new_batch --output /path/to/viewer
```

`pipelines/video2data/scripts/feedback/feedback_batch_controller.py` 可后台执行同一批次并每 45 秒刷新页面，失败最多再试两轮。它不会修改共享模型配额或停止其他服务。
观察数、异常候选数和人工确认数分别统计；历史人标不是完整的物理异常真值，当前不输出虚假的准确率。

## 连续帧诊断与18条回归

`pipelines/video2data/scripts/feedback/run_feedback_regression.sh` 复用现有模型客户端和反馈页，不改变原产线顺序。
输入是冻结的360条实验目录和原人标HTML；只选排除两项后的人标18条，再加用户指定的两条诊断视频。
人标和任务名称不发送给模型。两条诊断不混进18条指标的分母。

```bash
pipelines/video2data/scripts/feedback/run_feedback_regression.sh prepare --root "$EXPERIMENT" --baseline "$FROZEN_BATCH" --human-html "$HUMAN_HTML"
pipelines/video2data/scripts/feedback/run_feedback_regression.sh run --root "$EXPERIMENT" --viewer "$VIEWER" --cohort focus --workers 8 --prompt-key
pipelines/video2data/scripts/feedback/run_feedback_regression.sh run --root "$EXPERIMENT" --viewer "$VIEWER" --cohort human18 --workers 8 --prompt-key
pipelines/video2data/scripts/feedback/run_feedback_regression.sh verify --root "$EXPERIMENT"
```

- `focus` 保存原提示/原抽帧重测、同帧新提示、连续帧原提示、连续帧新提示，原提示和新提示共用同一输出Schema。
- 连续窗口沿原始PTS组织，每段最多48张原帧、最长约2秒，窗口重叠，检查所有原帧的覆盖集合。它不是导出切片，也不插帧。
- 成功请求校验文件摘要后复用；再次执行只补失败项。凭据隐藏输入，不写配置或请求记录。
- 模型回答中的“首帧”若不在本窗口内，单列为未知。这个字段不再连带否掉局部形变；“首帧已有却声称凭空出现”的直接矛盾仍需复核。
- 修复解析器时，对冻结原回复使用 `reparse --root "$EXPERIMENT" --output "$DERIVED" --viewer "$VIEWER"`，不重新推理、不覆盖原回答。
- 统一入口可能路由到不同服务实例。保留 `system_fingerprint` 和原回复；单次提示对照不构成严格可重复的模型消融实验。
- 人标18条包括实体出现、物体运动等宽泛现象，不能全部当成物理异常真值。没有正常负例时不计算总体准确率；视频入选也不等于原因和时间定位正确。

实际运行2026-10-30：18条回归+2条诊断共141份成功回复，两个HTTP失败单独补齐。
修改后18条为2条异常候选、16条未检出；两条额外诊断均进入候选。
逐帧对照仍发现木架时间定位错误、盒子初始部件位置描述不准确，以及广角透视误判风险，故不能宣布物理筛查达标，未扩大重跑360条。
诊断页由 `python -m video2data.tasks.evaluation.dataset_statistics.feedback_diagnosis --derived "$DERIVED" --viewer "$VIEWER" --notes "$AI_REVIEW_JSON"` 生成。
AI复看意见单独输入、单独展示，不改模型结果，也不冒充人工标签。

只读页面启动：`python -m video2data.web.backend.static_server --root "$VIEWER" --host 127.0.0.1 --port 8147`。同事访问时绑定已授权的局域网地址；仅分享整理后的 viewer 目录，不把仓库或实验根目录直接暴露。服务支持 HTTP Range，视频证据时间可以直接跳转。

## 按轮次翻页

`index.html` 是原始人标页面，保留原来的统计和全部标签；后面按页码展示早期综合、五路、V3、V6、两轮 Qwen 和连续帧验证，每轮一页。图表、分类列表和播放方式一致。顶部页码和上一页/下一页切换实验，列表底部的翻页只切换视频记录。同一视频可跨版本查看；没有进入本轮的视频会明确提示。连续帧页是18条回归加2条诊断，不能当作360条结果。

重新整理已保存结果：`pipelines/video2data/scripts/feedback/build_feedback_book.sh --viewer "$VIEWER" --human-html "$HUMAN_HTML"`。这一步不调用模型、不修改各版JSON；原人标排除两项后的统计保留在 `human.html`。

### DeepSeek历史结果核对

历史页明确写出 `deepseek-v4.1-flash-1017-h20`，不再只写V3/V6。四轮360条原结果分别是综合检查（0异常、1待确认）、早期五路（9异常）、V3（20异常、7待确认）、V6全量（1异常、10待确认）。另补一页8条先行试验（2异常、2待确认、4未检出），不拿小批回答替代全量结果。

`python -m video2data.tasks.evaluation.dataset_statistics.feedback_history --viewer "$VIEWER" --history "$HISTORY_SNAPSHOTS" --pilot "$PILOT_SNAPSHOTS"` 核对原结果模型名、sample_id、SHA-256及最终判断，保留首轮、复查、最终合并。随后重新运行 `build_feedback_book.sh`。`history_inventory.json` 明确列出已收录与缺少逐条结果的项目；Caption/指令检查不自动计入物理异常。已定位记录不等于所有历史试验都已收齐。

### 排除三类后的逐条对照

2026-10-30新增查看方式：排除“不跟随指令、出现无关无人机、初始图像不对”三个原因。混合标签和自由填写的其他原因保留，原始人标和模型结果不改。原95条问题中剩8条有具体原因，86条只有排除项，1条未写原因；这不是把其余视频判为物理正常。

```bash
PIPELINE_PYTHON=/path/to/python pipelines/video2data/scripts/feedback/build_feedback_scope.sh \
  --viewer /path/to/viewer --human-html /path/to/feedback-visualization.html \
  --visual-review /path/to/comparison28.json --notes /path/to/interpretation.json
PIPELINE_PYTHON=/path/to/python pipelines/video2data/scripts/feedback/build_feedback_book.sh \
  --viewer /path/to/viewer --human-html /path/to/feedback-visualization.html
```

`human_focus.html`沿用反馈页，逐条展示人标、各轮最终状态、原回答、此前AI复看和证据时间；`target_comparison.json`保留同源哈希核验及统计口径。未参与的小批结果不计为正常，视频入选与诊断原因正确分开。旧人标没有完整视频哈希及异常时间，不能把AI复看时间写成人标真值。这个对照不产生准确率，也不发起新推理。
