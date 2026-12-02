#!/usr/bin/env bash
# 密钥从 PIPELINE_MODEL_API_KEY 环境变量读取；不写入参数、脚本或日志。
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset.caption_comparison "$@"
