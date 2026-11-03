#!/bin/bash

cd ./ros_ws/ros_utils
source devel/setup.bash

SCENE_DIR=$1
PLY_FILE=$2
LIDAR_MODE="${LIDAR_MODE:-mid360}"

if [ -f "$PLY_FILE" ]; then
    roslaunch gspc_publisher gspc_publisher.launch \
        ply_file:="$PLY_FILE" \
        lidar_mode:="$LIDAR_MODE"
else
    echo "错误: PLY 文件不存在: $PLY_FILE"
    exit 1
fi
