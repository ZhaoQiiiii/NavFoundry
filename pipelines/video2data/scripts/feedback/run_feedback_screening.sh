#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
# 新输出目录；只选择反馈检查任务，沿用原工作流的冻结、恢复、outbox和独立验证。
# 用户可用 --settings 指定旧独立配置；默认读取 pipelines/video2data/configs/base.yaml 的 tasks.feedback_criteria。
exec "${PIPELINE_PYTHON:-python3}" -m video2data.workflows.web_video_to_dataset.visual_criteria \
  --task feedback_criteria "$@"
