#!/bin/bash

# 推导项目根目录
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# 读取参数
INIT_X=${1:-0.0}
INIT_Y=${2:-0.0}
INIT_Z=${3:-1.5}
echo "初始位置: x=$INIT_X, y=$INIT_Y, z=$INIT_Z"
sleep 1

# 加载 ego-planner-v3 workspace
V3_DEVEL="$SRC_DIR/ros_ws/ego-planner-v3/devel/setup.bash"
if [ -f "$V3_DEVEL" ]; then
    source "$V3_DEVEL"
else
    echo "错误: ego-planner-v3 workspace 未编译 ($V3_DEVEL 不存在)"
    echo "请先运行: bash scripts/utils/build.sh ego-planner"
    exit 1
fi

echo "正在启动 EGO-Planner v3..."
roslaunch ego_planner collect_sim.launch \
    init_x:=$INIT_X \
    init_y:=$INIT_Y \
    init_z:=$INIT_Z
