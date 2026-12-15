#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
# Key 仅从环境或 --ask-key 读取；prepare / report / verify 不需要 Key。
exec "${PIPELINE_PYTHON:-python3}" -m video2data.workflows.screening.visual_criteria "$@"
