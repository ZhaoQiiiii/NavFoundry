#!/bin/bash

# 推导项目根目录
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# 读取参数
INIT_X=${1:-0.0}
INIT_Y=${2:-0.0}
INIT_Z=${3:-1.5}
INIT_YAW=${4:-0.0}
echo "初始位置: x=$INIT_X, y=$INIT_Y, z=$INIT_Z, yaw=$INIT_YAW"

# 读取场景目录
SCENE_DIR=$(head -n 1 "$SRC_DIR/temp/scene.txt" 2>/dev/null || echo "")
echo "场景目录: $SCENE_DIR"
sleep 1

# occ 文件路径
OCC_FILE="$SCENE_DIR/output/3dgs_inflated.occ"
if [ ! -f "$OCC_FILE" ]; then
    echo "错误: 膨胀占据图不存在 ($OCC_FILE)"
    echo "请先运行 run_preprocess.sh 生成"
    exit 1
fi
echo "膨胀占据图: $OCC_FILE"

# 加载 planner workspace
PLANNER_DEVEL="$SRC_DIR/ros_ws/planner/devel/setup.bash"
if [ -f "$PLANNER_DEVEL" ]; then
    source "$PLANNER_DEVEL"
else
    echo "错误: planner workspace 未编译 ($PLANNER_DEVEL 不存在)"
    echo "请先运行: bash scripts/utils/build.sh gcopter"
    exit 1
fi

echo "正在启动 Gcopter..."
roslaunch gcopter run_in_collect.launch \
    init_x:=$INIT_X \
    init_y:=$INIT_Y \
    init_z:=$INIT_Z \
    init_yaw:=$INIT_YAW \
    occ_file:=$OCC_FILE
