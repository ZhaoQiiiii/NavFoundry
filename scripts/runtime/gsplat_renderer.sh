#!/bin/bash

cd "$(dirname "${BASH_SOURCE[0]}")/../../src/ros_utils/scripts/gsplat_renderer/" || exit 1

SCENE_DIR="$1"
PLY_DIR="$SCENE_DIR/output/3dgs.ply"
REDNERER_PARAMS_FILE="$PWD/renderer_params.yaml"

if [ ! -f "$PLY_DIR" ]; then
    echo -e "错误: 3dgs.ply 文件不存在: $PLY_DIR"
    echo -e "请检查场景目录: $SCENE_DIR \n"
    exit 1

elif [ ! -f "$REDNERER_PARAMS_FILE" ]; then
    echo -e "错误: renderer_params.yaml 文件不存在: $REDNERER_PARAMS_FILE"
    echo -e "请检查参数文件: $REDNERER_PARAMS_FILE \n"
    exit 1

else
    python3 gsplat_renderer_ros.py \
      --ply_file $PLY_DIR \
      --params_file $REDNERER_PARAMS_FILE \
      --enable_gimbal
fi