#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
# 新输出目录；只改变检查模板，沿用原工作流的冻结、恢复、outbox和独立验证。
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset.visual_criteria \
  "$@" --settings "$RUNTIME_ROOT/drone_pipeline/configs/tasks/feedback_criteria.v2.json"
