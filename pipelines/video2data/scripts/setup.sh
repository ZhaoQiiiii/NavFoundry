#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PROJECT_ROOT/pipelines:$PROJECT_ROOT"
cd "$PROJECT_ROOT"
exec "${PIPELINE_PYTHON:-python3}" -m video2data.core.profiles.setup_env "$@"
