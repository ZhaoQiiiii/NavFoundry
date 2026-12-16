#!/usr/bin/env bash
# 历史人标对照：只读文件，不调用模型、不改筛查结果。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m video2data.shared.tasks.evaluation.dataset_statistics.human_feedback_comparison "$@"
