#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PROJECT_ROOT/pipelines:$PROJECT_ROOT"
cd "$PROJECT_ROOT"
PYTHON="${PIPELINE_PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
        PYTHON="$PROJECT_ROOT/.venv/bin/python"
    else
        PYTHON="python3"
    fi
fi
exec "$PYTHON" -m video2data.core.review "$@"
