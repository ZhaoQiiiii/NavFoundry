# 长 Prompt 与视频严格筛选：五模型同批对照

输入是已有生成视频、实际送入生成服务的长 Prompt、原指令和原帧证据。
不重新生成视频，不把生成意图当观察结果，也不把模型输出当人工确认。

```mermaid
flowchart LR
    A[生成视频 + 长Prompt + 原指令] --> B[核验源SHA与Prompt原文]
    B --> C[无人工标签的原帧证据\n8fps / 4秒窗 / 重叠1秒]
    C --> D[各模型独立检查\nPrompt核对 + 画面异常]
    D --> E[问题 / 待确认 / 保留候选\n原回答、原帧号和PTS]
    E --> F[共同疑点补证据\n相同连续原帧和固定区域]
    F --> G[人工逐条确认]
    G --> H[冻结复核包与来源回查]
```

## 模块边界

| 部分 | 输入 | 处理 | 输出 |
|---|---|---|---|
| processing/filter/prompt_video_evidence | 原生成清单、已有解码帧 | 白名单提取字段；重新计算视频/图像SHA；核对分辨率、首尾和窗口覆盖 | input.jsonl、protocol.json、FROZEN.json、代码快照 |
| annotation/vlm_caption/prompt_video_screening | 单视频、单观察窗、统一模板 | Prompt逐项核对；独立画面检查；不接收人标和其他模型结果 | 原回答、具体对象/时间/参照、局部定位、引文与证据 |
| common/inference/codex_cli | 模板、同一组图片、固定模型名 | 每次创建新CLI进程和会话；核对实际turn_context；禁止评审期间使用工具 | 原JSON回答、模型身份、会话ID、用量与耗时 |
| workflows/.../prompt_video_screening | 冻结输入和指定模型组 | 阶段编排、互斥、签名校验、有限恢复 | 每次调用记录、360条进度、失败原因 |
| evaluation/dataset_statistics | 原回答及执行记录 | 原因汇总；保留任何具体疑点；执行失败不计正常 | 各组结果和独立原回答验收 |

五组是Terra、Luna、DeepSeek1017、Qwen3.8、Qwen3.5-4B。名称不代表验证了后台权重：
CLI身份来自实际会话元数据；MaaS来自实际响应的model字段。端点不匹配时不得替换模型。

## 单独启动和恢复

统一入口是 `pipelines/video2data/scripts/screening/run_prompt_video_screening.sh`，支持：

- `prepare --root ... --evidence ... --generation ...`：新建不可变实验，不覆盖旧版本。
- `verify-input --root ...`：重验源视频及图像内容摘要。
- `run --root ... --lane luna`：运行本组全部360条。
- `resume --root ... --lane luna`：成功且摘要正确的调用复用；失败调用最多三次尝试。
- `status --root ... --lane luna`：读取并重建进度。
- `verify --root ... --lane luna`：从原回答重新解析，核对落盘内容；不是模型准确率验收。

正式运行使用FROZEN旁的代码快照以及交付的各组脚本，防止主仓库后续编辑改变正在跑的实验。
每组独立锁、独立目录。`--limit`仅供启动验证，不代表全量完成。
MaaS凭据通过`DIFF_MAAS_API_KEY`环境变量提供，不写入参数文件或日志。TLS验证开启。

## 判断与页面口径

恢复所有历史人标分类，但原文引文、物理异常、未交代物体动作及画质原因分别留存。
自行开门在本实验严格业务规则下需要拦住；不能因此捏造形变，也不能称为已证明违反基本物理定律。
原成片首帧不冒充图生视频输入参考图。没有参考图只能核对Prompt起始描述。

模型只输出保留候选、不合格和待确认，执行失败另列。所有模型记录保持
`human_review=unreviewed`、`training_eligible=false`，直到真实人工操作确认。

## 当前实现与运行状态

准备、两路独立推理、模型身份核对、缓存恢复和原回答重解析已实现；真实运行进度以实验目录为准。
补充证据使用五组疑点并集，固定同一对象/参照区域并提供原帧率连续画面，最多两轮。
基础结果返回不等于补证据、人工确认或整体验收完成。

历史结果页面与人工标签保留。新实验不导入旧版Qwen结果冒充本轮调用。

## 整段视频，两次检查的独立版本

`whole_video_screening`是单独的新实验，不改写上述分窗基线：短视频使用全部
8fps原分辨率帧（本批42或65张，含首尾），先不提供Prompt作画面观察，成功后
用另一个独立会话核对长Prompt。第二步明确接收同一视频第一步的观察，不能
拿观察当人工真值，也不能让Prompt把已有具体疑点覆盖掉。

模型的临时工作目录及附件别名均不含任务名称。跨视频、人标和其他模型答案
保持隔离。每个正常样本每模型2次基础调用；失败重试与疑点补证据另计。
全量每模型720次基础调用，调用量下降不代表耗时或检出能力已经同比改善。

入口：`python -m video2data.workflows.web_video_to_dataset.whole_video_screening`。
先用`prepare --root ... --baseline ...`冻结同源360条和scene-group不交叉的分组，
再`run --root ... --lane luna --workers 4 --cohort development`。本轮固定63条开发集，
含原8条重点、木架和环绕盒子；297条未用于本轮调参。开发集结束进入
`waiting_regression_review`；记录回归取证和选择依据后才可启动`--cohort full`。
这不是未经人工验证就宣称筛查准确率提高的门槛。

只读监看由`video2data.web.backend.prompt_screening_monitor`发布。旧版路径为
`live_execution.html`，新版为`live_execution_two_pass.html`，两者分开统计。
新旧各8路同时运行时总并发为16，吞吐比较要注明共享账号与混跑负载。

### 前端怎么看

- `live_execution.html` / `live_execution_two_pass.html`：旧版和新版的在途调用、进度及最近返回。
- `live_results.html` / `live_results_two_pass.html`：按模型、任务和状态看单条结果。视频、原指令、实际生成Prompt、两轮描述、逐项判断、证据帧和调用耗时放在一起。
- 点击问题后的秒数可定位原视频；点击证据缩略图可放大。最终JSON原回答另行展开，来源摘要和协议版本仍可查看。
- 默认显示已经返回的结果。未完成的样本保持“检查中”，单路疑点保留但不冒充完整检查。人工确认未完成，训练准入保持关闭。

展示模块只读实验目录，在网页目录写展示副本，不修改已冻结输入和推理结果。
启动方式：`python -m video2data.web.backend.prompt_screening_monitor --root <实验目录> --output <网页目录> --page-name live_execution_two_pass.html`。
旧版去掉`--page-name`即可。网页目录沿用`video2data.web.backend.static_server`提供视频字节范围读取。

### 与原始人标对照

`live_human_compare.html`接入本轮分窗口四组及整段两次检查的Luna/Terra。
使用原始`feedback-visualization.html`的360条人标，并与`feedback-statistics.json`
逐项核对，保留265条正常、95条问题及全部多选/自由原因。本页不沿用历史排除口径。

`evaluation/dataset_statistics/prompt_screening_human.py`核对样本ID、文件名及两版
视频/Prompt摘要，按完整处理状态统计。人标附件没有完整视频SHA，不能声称已验证
历史人标所看视频的字节内容；各版模型之间的源SHA和PromptSHA要求一致。

明确一致率 =（人标问题且模型明确报问题 + 人标正常且模型未检出）/ 已完整检查且有人标的数量。
待确认保留黄色，留在上述分母但不计判对；未完成不进分母。另列人标问题找回率、
正常被列问题的分歧、明确作出判断的覆盖率，以及只在明确二分类子集内的一致率。
分歧不直接作为模型误报真值，命中同一条视频不证明诊断原因一致。
类别图另列“视频入选”和“同名类别”。后者只比较明确问题的类别编码，不证明
对象和时间一致；自由填写及未填写原因不自动匹配成诊断正确。

页面可以切到新旧四组共同完成的样本，避免把不同进度直接当作改进；开发集结果
和不同输入/模型协议仍不是随机抽样或严格单变量A/B。Qwen3.5-4B本轮多图入口
阻塞时显示无可计算结果，不能以0%代替。
跨模型比较新增“六组共同完成”：取配置中`comparison_eligible=true`各组的完整
样本交集，Luna/Terra新旧四组加DeepSeek1017、Qwen3.8使用完全相同的分母。
4B接口阻塞组显式设为false，仍在表中显示未完成，不伪造成0%准确率。

展示入口：`python -m video2data.web.backend.prompt_screening_human --config <本地来源配置> --output <网页目录>`。
配置指定原始人标HTML/统计JSON，以及每版`id/title/root/root_group/lane/model/native`。
每20秒只读重算，原回答、视频、证据时间和人标原文在同一播放窗口展示。

### 主机重启后续跑

先核对实际进程及工作目录，再对未占用的组重新使用原冻结代码入口。旧PID不代表
进程仍在；同组文件锁仍负责拦截重复启动。恢复只补缺失或失败的调用，成功结果
须通过签名和文件摘要校验。断电留下的在途标记应归档，不显示成新进程的在途请求。
已经完成的开发集保留等待对照状态，不绕过全量准入门槛。

本轮重启恢复把Luna/Terra合计限制为4个并发进程，MaaS两组各2路；只读监控
每5秒发布，人标对照每20秒发布，降低本机轮询负载。没有停止其他应用或改共享服务配置。
原生会话已完成但索引未写入的记录，只有核对最终原回答和实际模型身份后才恢复为成功；
缺失的耗时保持未知，不补造计时。
# 首轮未定样本的逐帧复查

从各版本首轮未定记录生成独立批次，原视频、人标和首轮结果只读。逐帧保存原帧号和 PTS；同一视频只解码一次。Terra、Luna 读取整段原帧；DeepSeek、Qwen 使用首尾概览和有重叠的连续窗口，每一帧都进入连续窗口。局部放大使用固定区域。

复查只给两种准入结果：保留、剔除。“模型报出明确问题”和“证据不足，暂不准入”分别统计。排队和执行失败没有准入结果。模型返回重复项时保留有证据的较严结论；漏答或证据无效的项不能放行。原回答不变，已完成的窗口校验后复用。

使用现有授权环境执行。先在源码目录准备新批次，再从批次的冻结代码目录分别启动模型。每个模型先验证一条最长样本；其后才处理该模型剩余记录。

```bash
python -m video2data.workflows.web_video_to_dataset.dense_review prepare --root "$RUN" --config "$COMPARISON_CONFIG"
cd "$RUN/code"
python -m video2data.workflows.web_video_to_dataset.dense_review advance --root "$RUN" --lane terra
```

其余模型分别用 `--lane luna`、`--lane deepseek1017`、`--lane qwen38`。旧批次遇到结构错误，可在原进程退出后用 `--recover-format-failures` 恢复；单个服务窗口仍最多两次请求。独立验收使用 `python -m video2data.tasks.evaluation.dataset_statistics.verify_dense_review --root "$RUN"`，页面发布使用 `python -m video2data.web.backend.dense_review --root "$RUN" --output "$VIEWER"`，两者均从仓库源码目录运行。
