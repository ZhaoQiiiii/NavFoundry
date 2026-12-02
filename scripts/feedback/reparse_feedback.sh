#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
# 只读旧批次原回复；输出到独立目录，不调用模型、不改旧状态。
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.tasks.evaluation.dataset_statistics.feedback_reparse "$@"
