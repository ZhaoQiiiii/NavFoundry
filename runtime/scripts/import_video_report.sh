#!/usr/bin/env bash
# 接已有生成视频报告，不重新生成；输出清单交给 run_batch.sh。
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.tasks.acquisition.synthetic.model_video_ingest.report_import "$@"
