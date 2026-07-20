#!/bin/bash

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WS="${1:-ego-planner-v3}"

PLANNER_WS="$SRC_DIR/ros_ws/planner"
cd "$PLANNER_WS"
if [ ! -f devel/setup.bash ]; then
    echo "错误: planner workspace 未编译 ($PLANNER_WS/devel/setup.bash 不存在)"
    exit 1
fi
source devel/setup.bash

case "$WS" in
    discrete|gcopter)
        roslaunch gcopter rviz.launch
        ;;
    *)
        roslaunch ego_planner rviz.launch
        ;;
esac
