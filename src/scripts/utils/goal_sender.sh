#!/bin/bash

# 参数:
#   --skip-yaw          跳过原地转向 (pub_yaw.py)，直接发送目标点
#   --continuous        从 stdin 读取全部目标点，逐行传给 pub_goal.py --continuous --stdin
#   位置参数 x y z xr yr zr yaw  单目标模式

SKIP_YAW=false
CONTINUOUS=false
FACE_CENTER_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-yaw)
            SKIP_YAW=true
            shift
            ;;
        --continuous)
            CONTINUOUS=true
            SKIP_YAW=true   # continuous 隐含 skip-yaw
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

if [ "$CONTINUOUS" = true ]; then
    # ============================================
    # 连续模式：从 stdin 读取全部目标点，一个进程顺序发送
    # ============================================

    echo "=========================================="
    echo "  Goal Sender 连续模式"
    echo "=========================================="

    # 一次性通知 data_saver 就绪（连续模式下 data_saver 已在运行）
    touch "$DATA_SAVER_READY_FILE" 2>/dev/null || true

    echo "正在从 stdin 读取目标点，顺序发送..."
    python3 "$(dirname "$0")/../../ros_ws/ros_utils/src/data_collection/pub_goal.py" \
        --continuous --stdin $FACE_CENTER_ARGS

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "所有目标点发送完成!"
    else
        echo "错误: 目标点发送失败！"
        exit 1
    fi

elif [ "$SKIP_YAW" = true ]; then
    # ============================================
    # 单目标模式，跳过原地转向
    # ============================================

    X=${1:-0.0}
    Y=${2:-0.0}
    Z=${3:-1.5}
    X_RANGE=${4:-0.2}
    Y_RANGE=${5:-0.2}
    Z_RANGE=${6:-0.2}
    YAW=${7:-0.0}

    echo "=========================================="
    echo "  Goal Sender (跳过原地转向)"
    echo "=========================================="

    echo "基础目标点: X=$X, Y=$Y, Z=$Z, Yaw=$YAW"
    echo "X轴随机范围: ±$X_RANGE 米"
    echo "Y轴随机范围: ±$Y_RANGE 米"
    echo "Z轴随机范围: ±$Z_RANGE 米"

    # 通知 data_saver 就绪
    touch "$DATA_SAVER_READY_FILE" 2>/dev/null || true

    echo "正在发送目标点..."
    if ! python3 "$(dirname "$0")/../../ros_ws/ros_utils/src/data_collection/pub_goal.py" \
        --center $X $Y $Z \
        --range $X_RANGE $Y_RANGE $Z_RANGE \
        --yaw $YAW $FACE_CENTER_ARGS; then
        echo "错误: 目标点发送失败！"
        exit 1
    fi
    echo "目标点发送完成!"

else
    # ============================================
    # 单目标模式，含原地转向（默认，兼容旧行为）
    # ============================================

    if [ $# -lt 3 ]; then
        echo "用法: $0 [--skip-yaw|--continuous] [x] [y] [z] [x_range] [y_range] [z_range] [yaw]"
        echo "参数说明:"
        echo "  --skip-yaw    跳过原地旋转，直接发送目标点"
        echo "  --continuous  从 stdin 读取全部目标点，顺序发送"
        echo "  x, y, z:      目标区域中心坐标 (默认: 0.0, 0.0, 1.5)"
        echo "  x_range, y_range, z_range: 各轴随机偏移半径 (默认: 0.2, 0.2, 0.2)"
        echo "  yaw:          目标姿态角度 (默认: 0.0)"
        exit 1
    fi

    echo "=========================================="
    echo "  Goal Sender 目标点发送脚本"
    echo "=========================================="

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
