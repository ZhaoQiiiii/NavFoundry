#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

X="${1:-0.0}"
Y="${2:-0.0}"
ROTATE_TIMEOUT="${ROTATE_TIMEOUT:-30}"

echo "=========================================="
echo "  Rotate 原地旋转脚本"
echo "=========================================="
echo "目标方向: X=$X, Y=$Y"

if ! timeout "$ROTATE_TIMEOUT" python3 \
    "$COLLECTION_ROOT/tools/data_collection/pub_yaw.py" "$X" "$Y"; then
    echo "错误: 原地旋转失败！" >&2
    exit 1
fi

echo "原地旋转完成！"
