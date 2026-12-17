#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$SCRIPT_DIR/config_entry.sh" exec "$0" "$@"
fi

echo "=========================================="
echo "  Goal Sender 目标点发送脚本"
echo "=========================================="

MULTI=false
FACE_CENTER_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --multi)
            MULTI=true
            shift
            ;;
        --face-center)
            FACE_CENTER_ARGS="--face-center $2 $3 $4"
            shift 4
            ;;
        *)
            break
            ;;
    esac
done

DATA_SAVER_READY_FILE="${DATA_SAVER_READY_FILE:-/tmp/data_saver_ready}"

wait_for_data_saver() {
    echo "等待 data_saver 就绪..."
    local ready_tries=0
    while [ ! -f "$DATA_SAVER_READY_FILE" ]; do
        sleep 0.2
        ready_tries=$((ready_tries + 1))
        if [ "$ready_tries" -ge 150 ]; then
            echo "错误: data_saver 未就绪，取消发送目标！" >&2
            return 1
        fi
    done
    echo "data_saver 已就绪，发送目标点..."
}

if [ "$MULTI" = true ]; then
    # 多目标模式，无原地转向；recorder 就绪后再发目标
    wait_for_data_saver || exit 1
    python3 "$COLLECTION_ROOT/tools/data_collection/pub_goal.py" \
        --multi --stdin $FACE_CENTER_ARGS

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "目标点发送完成!"
    else
        echo "错误: 目标点发送失败！(exit $EXIT_CODE)"
        exit "$EXIT_CODE"
    fi

else
    # 单目标模式；原地旋转已由 group.sh 在启动本脚本前完成

    X=${1:-0.0}
    Y=${2:-0.0}
    Z=${3:-1.5}
    YAW=${7:-0.0}

    echo "基础目标点: X=$X, Y=$Y, Z=$Z, Yaw=$YAW"

    wait_for_data_saver || exit 1

    echo "正在发送目标点..."
    python3 "$COLLECTION_ROOT/tools/data_collection/pub_goal.py" \
        --center $X $Y $Z \
        --offset "${OFFSET_FILE:-/tmp/offset.txt}" \
        --yaw $YAW $FACE_CENTER_ARGS
    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "错误: 目标点发送失败！(exit $EXIT_CODE)"
        exit "$EXIT_CODE"
    fi
    echo "目标点发送完成!"
fi
