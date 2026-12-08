#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"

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

PUB_YAW_DONE_FILE="${PUB_YAW_DONE_FILE:-/tmp/pub_yaw_done}"
DATA_SAVER_READY_FILE="${DATA_SAVER_READY_FILE:-/tmp/data_saver_ready}"

if [ "$MULTI" = true ]; then
    # 多目标模式，无原地转向；recorder 就绪后再发目标
    echo "等待 data_saver 就绪..."
    ready_tries=0
    while [ ! -f "$DATA_SAVER_READY_FILE" ]; do
        sleep 0.2
        ready_tries=$((ready_tries + 1))
        if [ "$ready_tries" -ge 150 ]; then
            echo "错误: data_saver 未就绪，取消发送目标！" >&2
            exit 1
        fi
    done
    echo "data_saver 已就绪，发送所有目标点..."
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
    # 单目标模式，含原地转向

    X=${1:-0.0}
    Y=${2:-0.0}
    Z=${3:-1.5}
    YAW=${7:-0.0}

    echo "基础目标点: X=$X, Y=$Y, Z=$Z, Yaw=$YAW"

    # 1. 原地旋转朝向目标点
    echo "正在原地旋转，面向目标区域中心 ($X, $Y)..."
    if ! python3 "$COLLECTION_ROOT/tools/data_collection/pub_yaw.py" "$X" "$Y"; then
        echo "错误: 原地旋转失败！"
        exit 1
    fi
    echo "原地旋转完成！"

    # 2. 通知 data_saver 开始记录
    touch "$PUB_YAW_DONE_FILE"

    # 3. 等待 data_saver 订阅就绪，然后发送目标点
    echo "等待 data_saver 就绪..."
    while [ ! -f "$DATA_SAVER_READY_FILE" ]; do sleep 0.2; done
    echo "data_saver 已就绪，发送目标点..."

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
