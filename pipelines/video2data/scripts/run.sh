#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUNTIME_ROOT="$PROJECT_ROOT/pipelines"
if [ -f "$PROJECT_ROOT/.envs/caption.env" ]; then
    # shellcheck disable=SC1090
    source "$PROJECT_ROOT/.envs/caption.env"
fi
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$RUNTIME_ROOT:$PROJECT_ROOT"
cd "$PROJECT_ROOT"
PYTHON="${PIPELINE_PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
        PYTHON="$PROJECT_ROOT/.venv/bin/python"
    else
        PYTHON="python3"
    fi
fi
exec "$PYTHON" -m video2data.core.runtime.run_video_dataset "$@"
