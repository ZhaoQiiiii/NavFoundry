# 原生成 Prompt 与人工标注对照

页面 `prompt_human.html` 用于逐条阅读原视频、短指令、生成长 Prompt 和历史人标。
支持任务/人标原因筛选、搜索、前后切换、0.25/0.5倍速及逐句中英对照。
原来的 `original.html` 同时保留统计与历史模型结果，视频详情内也可直接读中文 Prompt。

## 数据来源

- 原生成文本来自交接包 `manifest.jsonl` 的 `video_prompt`；原文保存在 `original_review_prompts.json`。
- 人标来自已核对的 `live_human_compare.json` 中 `human` 字段。发布时核对全部样本 ID、短指令和 Prompt 摘要。
- 图片使用原人标记录中的 `poster` 路径。图片是成片首帧，不是图生视频输入图；Prompt ID 不能用作图片文件名。
- 中文为辅助译文，不参与筛选或修改原人标。翻译请求只带英文，不带视频、短指令或任何人标及模型判断。
- 每句保留英文原文及字符位置，记录实际返回模型与原回答。数字、顺逆时针与句子一一对应检查；固定摄影术语另行校订，原模型译文仍保留。

## 运行

在现有 Python 环境执行，环境需有 `requests`。`DIFF_MAAS_API_KEY` 通过已有授权环境注入，禁止写入页面或提交到仓库。

```bash
python -m video2data.web.backend.translate_generation_prompts \
  --source /absolute/viewer/original_review_prompts.json \
  --output /absolute/translation-run --workers 8

python -m video2data.web.backend.publish_prompt_human \
  --viewer /absolute/viewer \
  --translations /absolute/translation-run
```

首个入口保存每条结果，原文摘要、翻译协议和模型均一致时复用，失败最多尝试三次。
第二个入口默认要求全量译文齐全；显式 `--allow-partial` 仅用于开发预览，缺译文的条目明确显示未完成。
发布不修改视频、原 Prompt、历史人工结论或任何模型筛选结果。

`records/` 保存模型原回答，`publication_verification.json` 记录发布数量与缺失项。翻译和视频数据留在运行目录，不提交 Git。
