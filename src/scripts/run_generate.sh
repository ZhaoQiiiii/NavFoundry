#!/bin/bash
set -euo pipefail

# 加载参数
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOGS_DIR="$PROJECT_ROOT/logs"

# 创建运行日志目录
LOG_DIR="$LOGS_DIR/generation/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
export LOG_DIR
exec > >(tee -a "$LOG_DIR/main.log") 2>&1

# TODO: 生成阶段逻辑（占位脚本），后续实现写在下方