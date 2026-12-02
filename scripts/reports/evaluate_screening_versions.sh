#!/usr/bin/env bash
# 只读已有结果，不发模型请求；人工标签可通过 --labels 指定。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.tasks.evaluation.dataset_statistics.screening_comparison "$@"
