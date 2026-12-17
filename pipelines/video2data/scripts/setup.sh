#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PROJECT_ROOT/pipelines:$PROJECT_ROOT"
cd "$PROJECT_ROOT"

PYTHON="${PIPELINE_PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    for candidate in python3 python3.13 python3.12 python3.11; do
        if command -v "$candidate" >/dev/null 2>&1 \
                && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
            PYTHON="$candidate"
            break
        fi
    done
fi
if [[ -z "$PYTHON" ]]; then
    echo "error: 需要 Python 3.11 或更高版本；请设置 PIPELINE_PYTHON 指向可用解释器" >&2
    exit 2
fi
exec "$PYTHON" -m video2data.core.profiles.setup_env "$@"
