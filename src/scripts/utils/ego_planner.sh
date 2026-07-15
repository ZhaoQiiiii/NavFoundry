#!/bin/bash

# 推导项目根目录
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# 读取参数
INIT_X=${1:-0.0}
INIT_Y=${2:-0.0}
INIT_Z=${3:-1.5}
OCC_RESOLUTION=${4:-0.1}
INFLATE_RADIUS=${5:-0.3}
echo "初始位置: x=$INIT_X, y=$INIT_Y, z=$INIT_Z"
echo "分辨率: $OCC_RESOLUTION, 膨胀半径: $INFLATE_RADIUS"

# 读取场景目录
SCENE_DIR=$(head -n 1 "$SRC_DIR/temp/scene.txt" 2>/dev/null || echo "")
echo "场景目录: $SCENE_DIR"
sleep 1

# 加载代码环境
EGO_DEVEL="$SRC_DIR/ros_ws/ego-planner-sfc/devel/setup.bash"
if [ -f "$EGO_DEVEL" ]; then
    source "$EGO_DEVEL"
else
    echo "错误: ego-planner-sfc workspace 未编译 ($EGO_DEVEL 不存在)"
    echo "请先运行: bash scripts/utils/build.sh ego-planner"
    exit 1
fi

# SFC 支持：自动检测场景目录下的 scene_sfc.bin
SFC_ENABLED="false"
SFC_MAP_FILE=""
if [ -n "$SCENE_DIR" ] && [ -f "$SCENE_DIR/output/sfc.bin" ]; then
    SFC_ENABLED="true"
    SFC_MAP_FILE="$SCENE_DIR/output/sfc.bin"
    echo "检测到 SFC 地图: $SFC_MAP_FILE"
else
    echo "未检测到 SFC 地图，使用纯局部规划！"
fi

echo "正在启动 EGO-Planner..."
roslaunch ego_planner collect_sim.launch \
    init_x:=$INIT_X \
    init_y:=$INIT_Y \
    init_z:=$INIT_Z \
    occ_resolution:=$OCC_RESOLUTION \
    obstacles_inflation:=$INFLATE_RADIUS \
    sfc_enabled:=$SFC_ENABLED \
    sfc_map_file:=$SFC_MAP_FILE
