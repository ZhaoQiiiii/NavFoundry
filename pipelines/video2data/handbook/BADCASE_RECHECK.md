# 生成视频：独立复查与矛盾提示

在已有五路画面检查上，对“物体出现/消失”和“物体形态异常”各增加一次独立请求。两次请求使用同一模型和原帧，只是提问角度不同，不是不同模型投票。任一轮明确异常，列为异常；任一轮有疑点，且没有明确异常，列为待看；两轮都未检出，才可能列为未检出。复查调用失败时，这一路标为失败，不按正常处理。

还会检查“前段描述为空、后段描述出现物体，却给正常结论”这种文字冲突。有冲突时转为待看，不自动认定物理异常。这个规则只覆盖有限表述，模型仍可能漏检；`未检出`不代表视频合格，更不是人工准确率。

本次先用 8 条已知案例对照，包含木架视频；不是独立标注测试集。检查采用每秒约 3 帧、最多 24 帧、最长边 512 像素。原视频、每次提问及原回答都保存；任务成功与视角一致性仍由其他检查处理。

本次只处理 `video_report` 的 360 条生成视频，其他数据集不包括在内。后台脚本等待 8 条对照和工程验收完成，且木架至少进入异常或待看，才自动开始 360 条；条件未满足会停止在待处理，不会报完成。老版本已完成/进行中记录保持原样。

## 手动启动新批次

```bash
ssh h20-lineage
cd /home/ubuntu/miles-badcase-v3-20261029/app
export PIPELINE_PYTHON=/home/ubuntu/miles-video-curation-v1/venv/bin/python
export PYTHONPATH=.:/home/ubuntu/miles-nav360-validation-20261028/monitor-deps
export BADCASE_PLAN=/diff/workspace/miles-nav360-audit-v2-20261028/handoff/plan.json
export BADCASE_ROOT=/diff/workspace/miles-badcase-v3-20261029/another_batch
read -r -s -p '模型 API Key: ' PIPELINE_MODEL_API_KEY
export PIPELINE_MODEL_API_KEY
printf '\n'
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh prepare --root "$BADCASE_ROOT" --plan "$BADCASE_PLAN" --preset v2
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh run --root "$BADCASE_ROOT" --workers 8 --background
bash pipelines/video2data/scripts/screening/run_badcase_specialists.sh status --root "$BADCASE_ROOT"
```

每个具体阶段仍可独立启动，见 `handbook/BADCASE_SPECIALISTS.md`。旧批次用旧代码快照，新规则另建目录，不可覆盖旧结果。页面可看主结果和两次原始判断；模型筛选结果不修改原视频、人工复核或训练准入。
