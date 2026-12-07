#!/bin/bash
# 启动 RViz：使用仓库自带的 collect.rviz（odom 指向 /super/sim/lidar_slam/odom）。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"
SUPER_WS="$REPO_ROOT/pipelines/scene2data/vendor/SUPER"
SUPER_DEVEL="$SUPER_WS/devel/setup.bash"
RVIZ_CONFIG="$SUPER_WS/src/super_planner/rviz/collect.rviz"

if [ ! -f "$SUPER_DEVEL" ]; then
    echo "错误: SUPER 未编译 ($SUPER_DEVEL 不存在)"
    exit 1
fi
if [ ! -f "$RVIZ_CONFIG" ]; then
    echo "错误: RViz 配置不存在 ($RVIZ_CONFIG)"
    exit 1
fi

# 加载 SUPER overlay 是为了 rviz_plugins/Goal3DTool 与
# package://perfect_drone_sim/meshes/fake_drone.dae 能被解析。
set +u
source /opt/ros/noetic/setup.bash
source "$SUPER_DEVEL"
set -u

case "$VISUALIZATION_MODE" in
    off) exit 0 ;;
    local) exec rviz -d "$RVIZ_CONFIG" ;;
    *) echo "错误: 无效显示模式" >&2; exit 1 ;;
esac
