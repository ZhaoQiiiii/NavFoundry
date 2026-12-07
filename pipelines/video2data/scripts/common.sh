#!/usr/bin/env bash
# video2data 分类入口共用的源码路径；保留调用方指定的 PYTHONPATH 优先级。
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUNTIME_ROOT="$PROJECT_ROOT/pipelines"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$RUNTIME_ROOT:$PROJECT_ROOT"
cd "$PROJECT_ROOT"
