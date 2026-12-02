#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG="${DATA_CONVERT_CONFIG:-${ROOT}/wm_pipeline/tasks/acquisition/data_convert/dataset/data_config.py}"

python3 "${ROOT}/wm_pipeline/tasks/acquisition/data_convert/data_convert.py" \
  --config "${CONFIG}"
