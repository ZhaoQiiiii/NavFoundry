#!/bin/bash

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WS="${1:-ego-planner-v3}"

case "$WS" in
    discrete|gcopter)
        WS_PATH="$SRC_DIR/ros_ws/gcopter"
        cd "$WS_PATH"
        if [ -f devel/setup.bash ]; then
            source devel/setup.bash
        else
            echo "错误: gcopter workspace 未编译 ($WS_PATH/devel/setup.bash 不存在)"
            exit 1
        fi
        roslaunch gcopter rviz.launch
        ;;
    *)
        WS_PATH="$SRC_DIR/ros_ws/ego-planner-v3"
        cd "$WS_PATH"
        if [ -f devel/setup.bash ]; then
            source devel/setup.bash
        else
            echo "错误: ego-planner-v3 workspace 未编译 ($WS_PATH/devel/setup.bash 不存在)"
            exit 1
        fi
        roslaunch ego_planner rviz.launch
        ;;
esac
