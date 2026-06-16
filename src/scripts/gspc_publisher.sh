#!/bin/bash

cd ./ros_ws/ros_utils
source devel/setup.bash

SCENE_DIR=${1:-/home/wzq}
PLY_DIR="$SCENE_DIR/3dgs_denoised.ply"

if [ -f "$PLY_DIR" ]; then
    roslaunch gspc_publisher gspc_publisher.launch ply_file:="$PLY_DIR"
else
    echo "错误: PLY 文件不存在: $PLY_DIR"
    echo "请检查场景目录: $SCENE_DIR"
    exit 1
fi
