#!/bin/bash
set -euo pipefail

# ZeroFoundry scene2data 采集与管理入口。
# 旧用法 `run_collect.sh --scene NAME ...` 仍然等价于 `run_collect.sh scene --scene NAME ...`。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SCRIPTS_ROOT="$REPO_ROOT/runtime/scene2data/scripts"

usage() {
    cat <<'EOF'
用法: run_collect.sh [模式] [选项]

模式:
  scene         单场景采集（默认）
  all           全场景循环采集
  batch         批量调度采集
  manager       采集数据管理

全局选项:
  --config FILE  scene2data YAML（必须在 runtime/scene2data/configs/ 下，默认 base.yaml）

示例:
  run_collect.sh --scene 0001_839920 --rviz
  run_collect.sh all --limit 5 --dry-run
  run_collect.sh batch --batch-id batch_demo
  run_collect.sh manager all
EOF
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
esac

CONFIG_FILE=""
ARGS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --config)
            [ "$#" -ge 2 ] || { echo "错误: --config 需要文件路径" >&2; exit 2; }
            CONFIG_FILE="$2"
            shift 2
            ;;
        --config=*)
            CONFIG_FILE="${1#--config=}"
            shift
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done
set -- "${ARGS[@]+"${ARGS[@]}"}"

if [ -n "$CONFIG_FILE" ]; then
    CONFIG_FILE="$(realpath "$CONFIG_FILE" 2>/dev/null)" || {
        echo "错误: 配置文件不存在: $CONFIG_FILE" >&2
        exit 2
    }
    CONFIGS_ROOT="$REPO_ROOT/runtime/scene2data/configs"
    case "$CONFIG_FILE" in
        "$CONFIGS_ROOT"/*) ;;
        *)
            echo "错误: 配置文件必须位于 $CONFIGS_ROOT 下: $CONFIG_FILE" >&2
            exit 2
            ;;
    esac
    export COLLECTION_CONFIG="$CONFIG_FILE"
fi

mode="${1:-scene}"
case "$mode" in
    -h|--help)
        usage
        exit 0
        ;;
    scene)
        shift
        exec bash "$SCRIPTS_ROOT/cli/scene.sh" "$@"
        ;;
    all|batch|manager)
        shift
        exec bash "$SCRIPTS_ROOT/cli/$mode.sh" "$@"
        ;;
    -*)
        # 兼容旧用法：run_collect.sh --scene ... / --rviz ...
        exec bash "$SCRIPTS_ROOT/cli/scene.sh" "$@"
        ;;
    *)
        echo "错误: 未知模式 '$mode'" >&2
        usage >&2
        exit 2
        ;;
esac
