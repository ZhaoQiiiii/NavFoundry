#!/bin/bash

if [ $# -lt 3 ]; then
    echo "用法: $0 [x] [y] [z] [x_range] [y_range] [z_range] [roll] [pitch] [yaw]"
    echo "参数说明:"
    echo "  x, y, z: 目标区域中心坐标 (默认: 0.0, 0.0, 1.5)"
    echo "  x_range, y_range, z_range: 各轴随机偏移半径 (默认: 1.0, 1.0, 0.5)"
    echo "  roll, pitch, yaw: 目标姿态角度 (默认: 0.0, 0.0, 0.0)"
    exit 1
fi

echo "=========================================="
echo "  Goal Sender 目标点发送脚本"
echo "=========================================="


BASE_X=${1:-0.0}
BASE_Y=${2:-0.0}
BASE_Z=${3:-1.5}
RANDOM_RANGE_X=${4:-1.0}
RANDOM_RANGE_Y=${5:-1.0}
RANDOM_RANGE_Z=${6:-0.5}
ROLL=${7:-0.0}
PITCH=${8:-0.0}
YAW=${9:-0.0}

echo "基础目标点: ($BASE_X, $BASE_Y, $BASE_Z)"
echo "X轴随机范围: ±$RANDOM_RANGE_X 米"
echo "Y轴随机范围: ±$RANDOM_RANGE_Y 米"
echo "Z轴随机范围: ±$RANDOM_RANGE_Z 米"
echo "姿态角度: roll=$ROLL, pitch=$PITCH, yaw=$YAW"


# 1. 生成随机目标点坐标
OFFSET_X=$(python3 -c "import random; print(f'{random.uniform(-$RANDOM_RANGE_X, $RANDOM_RANGE_X):.3f}')")
OFFSET_Y=$(python3 -c "import random; print(f'{random.uniform(-$RANDOM_RANGE_Y, $RANDOM_RANGE_Y):.3f}')")
OFFSET_Z=$(python3 -c "import random; print(f'{random.uniform(-$RANDOM_RANGE_Z, $RANDOM_RANGE_Z):.3f}')")

FINAL_X=$(python3 -c "print(f'{$BASE_X + $OFFSET_X:.3f}')")
FINAL_Y=$(python3 -c "print(f'{$BASE_Y + $OFFSET_Y:.3f}')")
FINAL_Z=$(python3 -c "print(f'{$BASE_Z + $OFFSET_Z:.3f}')")

echo -e "随机偏移量: X=$OFFSET_X, Y=$OFFSET_Y, Z=$OFFSET_Z"
echo -e "最终目标点: ($FINAL_X, $FINAL_Y, $FINAL_Z)\n"


# 2. 原地旋转朝向目标点
echo "正在原地旋转，面向目标点 ($FINAL_X, $FINAL_Y)..."
if ! python3 "$(dirname "$0")/pub_yaw.py" "$FINAL_X" "$FINAL_Y"; then
    echo "错误: 原地旋转失败！"
    exit 1
fi
echo "旋转完成！"


# 3. 通知 data_saver 开始记录
touch ${PUB_YAW_DONE_FILE:-/tmp/pub_yaw_done}


# 4. 向目标点移动
echo "正在发送目标点..."
if ! python3 "$(dirname "$0")/pub_goal.py" $FINAL_X $FINAL_Y $FINAL_Z $ROLL $PITCH $YAW; then
    echo "错误: 目标点发送失败！"
    exit 1
fi
echo "目标点发送完成!"
