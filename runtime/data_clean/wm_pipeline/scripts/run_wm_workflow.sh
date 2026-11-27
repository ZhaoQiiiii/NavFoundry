#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

config="${ROOT}/wm_pipeline/configs/wm_config.py"

python "${ROOT}/wm_pipeline/workflows/wm_workflow.py" --config "${config}"
