#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
# 只整理保存好的各轮结果；不会调用模型或更改分类。
exec "${PIPELINE_PYTHON:-python3}" -m video2data.shared.tasks.evaluation.dataset_statistics.feedback_book "$@"
