#!/usr/bin/env bash
# 已发布的视频补做生成画面筛选；算法在 annotation，调度在 workflows。
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset.physical_screening "$@"
