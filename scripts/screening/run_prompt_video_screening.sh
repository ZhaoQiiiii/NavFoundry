#!/usr/bin/env bash
set -euo pipefail
# PIPELINE_PYTHON/PYTHONPATH can point at the frozen interpreter/source snapshot.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m video2data.workflows.web_video_to_dataset.prompt_video_screening "$@"
