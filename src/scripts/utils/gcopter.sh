#!/bin/bash
#
# GCOPTER 启动脚本
#
# 用法: bash gcopter.sh [init_x] [init_y] [init_z]
#

echo "=========================================="
echo "  GCOPTER Planner 启动脚本"
echo "=========================================="

# 推导项目根目录
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# 初始化位置
INIT_X=${1:-0.0}
INIT_Y=${2:-0.0}
INIT_Z=${3:-1.5}

echo "初始位置: x=$INIT_X, y=$INIT_Y, z=$INIT_Z"

# 读取场景目录
SCENE_DIR=$(head -n 1 "$SRC_DIR/temp/scene.txt" 2>/dev/null || echo "")
if [ -z "$SCENE_DIR" ]; then
    echo "警告: 无法读取场景路径 (temp/scene.txt)，将不加载占据栅格"
fi

echo "场景目录: $SCENE_DIR"

# 占据栅格路径: 规划用预膨胀图 3dgs_inflated.occ (collect_sim.launch 默认 DilateRadius=0,
# 不再自膨胀)。未膨胀原始图的可视化由 pub_occ_map.py 节点单独发布。
SCENE_NAME=$(basename "$SCENE_DIR")
OCC_FILE="$SCENE_DIR/3dgs_inflated.occ"

sleep 1

# Source gcopter workspace devel
GCOPTER_DEVEL="$SRC_DIR/ros_ws/gcopter/devel/setup.bash"
if [ -f "$GCOPTER_DEVEL" ]; then
    source "$GCOPTER_DEVEL"
else
    echo "错误: gcopter workspace 未编译 ($GCOPTER_DEVEL 不存在)"
    echo "请先运行: bash scripts/utils/build.sh gcopter"
    exit 1
fi

echo "正在启动 GCOPTER..."
roslaunch gcopter collect_sim.launch \
    occ_file:="$OCC_FILE" \
    init_x:=$INIT_X \
    init_y:=$INIT_Y \
    init_z:=$INIT_Z
