#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset.local_screening "$@"
