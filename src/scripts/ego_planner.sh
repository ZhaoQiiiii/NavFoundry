#!/bin/bash

echo "=========================================="
echo "  EGO-Planner 启动脚本"
echo "=========================================="

cd ./ros_ws/EGO-Planner
source devel/setup.bash

INIT_X=${1:-0.0}
INIT_Y=${2:-0.0}
INIT_Z=${3:-1.5}

echo "初始位置: x=$INIT_X, y=$INIT_Y, z=$INIT_Z"
sleep 1

echo "正在启动 EGO-Planner..."
roslaunch ego_planner collect_sim.launch \
    init_x:=$INIT_X \
    init_y:=$INIT_Y \
    init_z:=$INIT_Z \




