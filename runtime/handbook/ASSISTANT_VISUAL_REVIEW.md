# 360 条助手直接复看

这轮没有调用 Qwen、DeepSeek 或其他模型接口。当前助手看原视频的取证帧，逐条写观察记录；整理程序只做哈希核对、汇总和网页导出，不会自动给视频判好坏。

## 实际查看范围

同一批 360 条、18 个任务。每条先看含首尾的 12 张全范围帧；12 条疑点另外看约每秒 4 帧的局部区间。完整解码用于检查文件与提取证据，不等于助手把每一帧都看过。

本轮结果：353 条暂留、3 条建议剔除、4 条待确认。它是抽帧复看的候选清单，不是人标真值或通过验收的训练集。帧间短暂异常仍可能遗漏；不根据原指令完成情况剔除。

3 条建议剔除：木架 `landing_in_objects_d4a0786cefe7`（3.0–6.75 秒，表面痕迹变为立体物体）；白盒 `surrounding_objects_86c84ccedd6d`（1.75–6.25 秒，盖边结构变化）；木桌 `translation_1d99a5f303a3`（3.5–5.125 秒，底脚与地缝的接触关系变化）。具体帧和判断保留在页面，等使用者复核。

## 输入与输出

- `manifest.json`：360 条视频的路径、SHA-256、原始 PTS 与首轮取证帧号。
- `reviews_first_pass.json`：第一遍记录，冻结保留。
- `reviews.json`：最终助手记录；含第一遍观察及加密帧的修订依据。
- `dense/manifest.json`：疑点帧号、固定裁剪区域、证据图。
- `export/usable_candidate.json`、`exclude_candidate.json`、`needs_review.json`：三份互斥清单，合计 360 条；原文件保留。
- `verification.json`：独立重新校验源文件、覆盖范围、记录与导出摘要。该校验不证明视觉判断正确。

所有记录保留 `human_ground_truth=false` 和 `training_eligible=false`。不要用这一轮 AI 复看结果回填人工标签或计算所谓人工准确率。旧人标及模型结果只供并排查看。

## 重新整理页面

在仓库根目录，使用已经写好的复看记录：

```sh
python -m drone_pipeline.tasks.evaluation.dataset_statistics.assistant_visual \
  --root "$VISUAL_REVIEW_ROOT" --viewer "$FEEDBACK_VIEWER_ROOT"
python -m drone_pipeline.tasks.evaluation.dataset_statistics.feedback_book \
  --viewer "$FEEDBACK_VIEWER_ROOT" --human-html "$ORIGINAL_HUMAN_HTML"
```

依赖 Pillow。`VISUAL_REVIEW_ROOT` 指向本轮证据目录，`FEEDBACK_VIEWER_ROOT` 是已有的多版本反馈页目录。输入有缺项、原视频哈希变化或证据帧越界时，程序中止。命令不会重新调用模型，也不会删除视频。后续人工处置应单独追加，不覆盖本轮助手记录。
