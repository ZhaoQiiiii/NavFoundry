# 接入内部 H3 导航视频报告

> 历史记录：本文描述旧九阶段/Qwen 标注链路；该链路、旧发布页面与相关入口已退出支持，以下内容仅用于追溯。

入口：`pipelines/video2data/scripts/pipeline/import_video_report.sh --report 包内video_report目录 --output 新交接目录 --process-root 新处理目录 --template 已验证的运行配置 --namespace-prefix InternalH3_日期`。

接入模块在 `core/stages/register/report_import.py`。只接清单中的文件，逐文件计算 SHA-256；同目录多余视频列入审计，不补进样本数。原始清单逐行另存，任务、Prompt、seed、模型路径和原初筛均能回查。原初筛不进入本次模型的输入，更不能转成人工通过。

随后用 `pipelines/video2data/scripts/pipeline/run_video_dataset.py --config <运行配置> --video <mp4>` 逐条运行；旧的批处理与集合页入口已随筛查/多数据集分支删除，单批次结果用 `serve_results.sh` 查看。18 类任务分别运行，单组不超过 64 条；配置可写 namespace 和 display_name，使页面和血缘名称对应实际任务与日期。预处理、对齐、标注、切分、发布顺序不变。

本次验证关心三件事：程序能否读完并导出；Caption、轨迹和指令判断是否受画面支持；来源、生成意图和阶段运行能否回查。生成方判断与本轮模型判断的差异属于待复核候选，不能当成人工准确率。没有飞控真值，不验收真实距离、碰撞间隙或精确环绕角度。未复核保持 training_eligible=false。

配置、权重与输入冻结后再运行。失败可按组和阶段恢复；已经发布的批次只验收，不覆盖。新参数使用新目录。原视频、模型权重和密钥不得提交到 Git。
