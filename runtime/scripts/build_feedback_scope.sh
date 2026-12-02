#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# 只读人标、保存的模型结果和复看说明；不调用模型、不替换历史结论。
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.tasks.evaluation.dataset_statistics.feedback_scope "$@"
