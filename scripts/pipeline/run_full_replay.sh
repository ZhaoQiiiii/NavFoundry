#!/usr/bin/env bash
# 新批次先 run_batch.sh prepare，再从原片执行全链路及五路检查。
# 密钥只从环境读取；断点恢复沿用同一固定配置，不能在旧发布目录改参数。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset.full_replay "$@"
