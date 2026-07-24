#!/bin/bash

# 推导项目根目录
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# 读取参数
INIT_X=${1:-0.0}
INIT_Y=${2:-0.0}
INIT_Z=${3:-1.5}
INIT_YAW=${4:-0.0}
echo "初始位置: x=$INIT_X, y=$INIT_Y, z=$INIT_Z, yaw=$INIT_YAW"
sleep 1

# 加载 planner workspace
PLANNER_DEVEL="$SRC_DIR/ros_ws/planner/devel/setup.bash"
if [ -f "$PLANNER_DEVEL" ]; then
    source "$PLANNER_DEVEL"
else
    echo "错误: planner workspace 未编译 ($PLANNER_DEVEL 不存在)"
    echo "请先运行: bash scripts/utils/build.sh ego-planner"
    exit 1
fi

echo "正在启动 EGO-Planner v3..."
roslaunch ego_planner run_in_collect.launch \
    init_x:=$INIT_X \
    init_y:=$INIT_Y \
    init_z:=$INIT_Z \
    init_yaw:=$INIT_YAW
