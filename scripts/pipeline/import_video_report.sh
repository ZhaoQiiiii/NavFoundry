#!/usr/bin/env bash
# 接已有生成视频报告，不重新生成；输出清单交给 run_batch.sh。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.tasks.acquisition.synthetic.model_video_ingest.report_import "$@"
