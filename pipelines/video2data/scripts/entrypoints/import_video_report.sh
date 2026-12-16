#!/usr/bin/env bash
# 接已有生成视频报告，不重新生成；输出清单供 run_video_dataset.py 使用。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m video2data.core.stages.register.report_import "$@"
