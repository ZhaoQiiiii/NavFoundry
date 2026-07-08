#!/bin/bash

if [ $# -lt 3 ]; then
    echo "用法: $0 [x] [y] [z] [x_range] [y_range] [z_range] [yaw]"
    echo "参数说明:"
    echo "  x, y, z: 目标区域中心坐标 (默认: 0.0, 0.0, 1.5)"
    echo "  x_range, y_range, z_range: 各轴随机偏移半径 (默认: 0.2, 0.2, 0.2)"
    echo "  yaw: 目标姿态角度 (默认: 0.0)"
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
touch ${PUB_YAW_DONE_FILE:-/tmp/pub_yaw_done}


# 3. 等待 data_saver 订阅就绪，然后发送目标点
echo "等待 data_saver 就绪..."
while [ ! -f ${DATA_SAVER_READY_FILE:-/tmp/data_saver_ready} ]; do sleep 0.2; done
echo "data_saver 已就绪，发送目标点..."

echo "正在发送目标点..."
if ! python3 "$(dirname "$0")/../../ros_ws/ros_utils/src/data_collection/pub_goal.py" \
    --center $X $Y $Z \
    --range $X_RANGE $Y_RANGE $Z_RANGE \
    --yaw $YAW; then
    echo "错误: 目标点发送失败！"
    exit 1
fi
echo "目标点发送完成!"
