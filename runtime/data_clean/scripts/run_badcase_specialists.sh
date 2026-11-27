#!/usr/bin/env bash
# 在服务器执行；密钥由环境变量提供，脚本和日志中不保存密钥。
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset.badcase_specialists "$@"
