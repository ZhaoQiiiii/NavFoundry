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


# 1. 生成随机目标点坐标
OFFSET_X=$(python3 -c "import random; print(f'{random.uniform(-$X_RANGE, $X_RANGE):.3f}')")
OFFSET_Y=$(python3 -c "import random; print(f'{random.uniform(-$Y_RANGE, $Y_RANGE):.3f}')")
OFFSET_Z=$(python3 -c "import random; print(f'{random.uniform(-$Z_RANGE, $Z_RANGE):.3f}')")

FINAL_X=$(python3 -c "print(f'{$X + $OFFSET_X:.3f}')")
FINAL_Y=$(python3 -c "print(f'{$Y + $OFFSET_Y:.3f}')")
FINAL_Z=$(python3 -c "print(f'{$Z + $OFFSET_Z:.3f}')")

echo -e "随机偏移量: Offset_X=$OFFSET_X, Offset_Y=$OFFSET_Y, Offset_Z=$OFFSET_Z"
echo -e "最终目标点: Final_X=$FINAL_X, Final_Y=$FINAL_Y, Final_Z=$FINAL_Z, Yaw=$YAW\n"


# 2. 原地旋转朝向目标点
echo "正在原地旋转，面向目标点 ($FINAL_X, $FINAL_Y)..."
if ! python3 "$(dirname "$0")/pub_yaw.py" "$FINAL_X" "$FINAL_Y"; then
    echo "错误: 原地旋转失败！"
    exit 1
fi
echo "原地旋转完成！"


# 3. 通知 data_saver 开始记录
touch ${PUB_YAW_DONE_FILE:-/tmp/pub_yaw_done}


# 4. 等待 data_saver 订阅就绪，然后发送目标点
echo "等待 data_saver 就绪..."
while [ ! -f ${DATA_SAVER_READY_FILE:-/tmp/data_saver_ready} ]; do sleep 0.2; done
echo "data_saver 已就绪，发送目标点..."

echo "正在发送目标点..."
if ! python3 "$(dirname "$0")/pub_goal.py" $FINAL_X $FINAL_Y $FINAL_Z $YAW; then
    echo "错误: 目标点发送失败！"
    exit 1
fi
echo "目标点发送完成!"
