#!/bin/bash

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../src" && pwd)"

PLANNER_WS="$SRC_DIR/ros_ws/planner"
cd "$PLANNER_WS"
if [ ! -f devel/setup.bash ]; then
    echo "错误: planner workspace 未编译 ($PLANNER_WS/devel/setup.bash 不存在)"
    exit 1
fi
source devel/setup.bash

roslaunch gcopter rviz.launch
