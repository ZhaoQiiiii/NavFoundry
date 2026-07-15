#!/bin/bash
#
# 未膨胀占据栅格可视化发布 (pub_occ_map.py)
# 读取场景 3dgs.occ, 实时发布 PointCloud2 到 /voxel_map_raw_vis 供 RViz 显示。
#
# 用法: bash occ_map_publisher.sh <scene_dir>
#

cd "$(dirname "${BASH_SOURCE[0]}")/../../ros_ws/ros_utils"
source devel/setup.bash

SCENE_DIR=${1:-/home/wzq}
OCC_FILE="$SCENE_DIR/output/3dgs.occ"

if [ -f "$OCC_FILE" ]; then
    python3 src/data_collection/pub_occ_map.py --occ-file "$OCC_FILE"
else
    echo "错误: 未膨胀占据栅格不存在: $OCC_FILE"
    echo "请检查场景目录: $SCENE_DIR"
    exit 1
fi
