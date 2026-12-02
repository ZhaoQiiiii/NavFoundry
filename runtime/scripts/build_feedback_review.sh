#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.tasks.evaluation.dataset_statistics.feedback_review "$@"
