#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# 只整理保存好的各轮结果；不会调用模型或更改分类。
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.tasks.evaluation.dataset_statistics.feedback_book "$@"
