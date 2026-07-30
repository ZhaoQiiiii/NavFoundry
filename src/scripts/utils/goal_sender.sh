#!/bin/bash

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
    # 多目标模式，无原地转向

    touch "$DATA_SAVER_READY_FILE" 2>/dev/null || true

    echo "正在发送所有目标点..."
    python3 "$(dirname "$0")/../../ros_ws/ros_utils/src/data_collection/pub_goal.py" \
        --multi --stdin $FACE_CENTER_ARGS

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "目标点发送完成!"
    else
        echo "错误: 目标点发送失败！"
        exit 1
    fi

else
    # 单目标模式，含原地转向

    X=${1:-0.0}
    Y=${2:-0.0}
    Z=${3:-1.5}
    X_RANGE=${4:-0.2}
    Y_RANGE=${5:-0.2}
    Z_RANGE=${6:-0.2}
    YAW=${7:-0.0}

    echo "基础目标点: X=$X, Y=$Y, Z=$Z, Yaw=$YAW"
    echo "X轴随机范围: ±$X_RANGE 米"
    echo "Y轴随机范围: ±$Y_RANGE 米"
    echo "Z轴随机范围: ±$Z_RANGE 米"

    # 1. 原地旋转朝向目标点
    echo "正在原地旋转，面向目标区域中心 ($X, $Y)..."
    if ! python3 "$(dirname "$0")/../../ros_ws/ros_utils/src/data_collection/pub_yaw.py" "$X" "$Y"; then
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
    if ! python3 "$(dirname "$0")/../../ros_ws/ros_utils/src/data_collection/pub_goal.py" \
        --center $X $Y $Z \
        --range $X_RANGE $Y_RANGE $Z_RANGE \
        --yaw $YAW $FACE_CENTER_ARGS; then
        echo "错误: 目标点发送失败！"
        exit 1
    fi
    echo "目标点发送完成!"
fi
