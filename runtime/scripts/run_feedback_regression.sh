#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# prepare 冻结18条回归+2条诊断；focus先看两条，再以human18运行回归。
# 使用 --prompt-key 以隐藏输入方式提供凭据，不写入配置、命令历史或日志。
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset.feedback_regression "$@"
