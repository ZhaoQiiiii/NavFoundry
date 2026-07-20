#!/usr/bin/env bash
set -euo pipefail

# 路径配置
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EGO_PLANNER_WS="$ROOT/ros_ws/ego-planner-v3"
GCOPTER_WS="$ROOT/ros_ws/gcopter"
ROS_UTILS_WS="$ROOT/ros_ws/ros_utils"

# 创建运行日志目录
PROJECT_ROOT="$(cd "$ROOT/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs/building/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/main.log") 2>&1

DEFAULT_TARGET="all"  # all | ego-planner | gcopter | ros-utils
TARGET="${1:-$DEFAULT_TARGET}"

usage() {
    echo "Usage: bash scripts/utils/build.sh [all|ego-planner|gcopter|ros-utils]" >&2
}

require_dir() {
    local dir="$1"
    if [[ ! -d "$dir" ]]; then
        echo "Directory not found: $dir" >&2
        exit 1
    fi
}

if command -v ccache &>/dev/null; then
    export CCACHE_DIR="${CCACHE_DIR:-$HOME/.ccache}"
    export CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-10G}"
    CCACHE_FLAGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
    echo "[info] ccache enabled (max ${CCACHE_MAXSIZE}, dir ${CCACHE_DIR})"
else
    CCACHE_FLAGS=""
    echo "[info] ccache not found — install 'ccache' for faster rebuilds" >&2
fi

CMAKE_ARGS=(
    -DCMAKE_EXPORT_COMPILE_COMMANDS=1
    -DPYTHON_EXECUTABLE=/usr/bin/python3
    -DCMAKE_CXX_FLAGS="-Wl,--as-needed"
    $CCACHE_FLAGS
)

NPROC="$(nproc)"
CATKIN_JOBS="-j${NPROC} -p${NPROC}"


enable_env_cache() {
    local ws="$1"
    (
        cd "$ws"
        if ! grep -q 'use_env_cache: true' .catkin_tools/profiles/default/build.yaml 2>/dev/null; then
            catkin config --env-cache
            echo "[info] env-cache enabled for $(basename "$ws")"
        fi
    )
}

build_ego_planner() {
    require_dir "$EGO_PLANNER_WS"
    echo "[build] ego-planner workspace: $EGO_PLANNER_WS"
    (
        cd "$EGO_PLANNER_WS"
        [ ! -d .catkin_tools ] && catkin init
        enable_env_cache "$EGO_PLANNER_WS"
        catkin build --force-color $CATKIN_JOBS --cmake-args "${CMAKE_ARGS[@]}"
    )
}

build_gcopter() {
    require_dir "$GCOPTER_WS"
    echo "[build] gcopter workspace: $GCOPTER_WS"
    (
        cd "$GCOPTER_WS"
        [ ! -d .catkin_tools ] && catkin init
        enable_env_cache "$GCOPTER_WS"
        catkin build --force-color $CATKIN_JOBS --cmake-args "${CMAKE_ARGS[@]}"
    )
}

build_ros_utils() {
    require_dir "$ROS_UTILS_WS"
    echo "[build] ros_utils workspace: $ROS_UTILS_WS"
    (
        cd "$ROS_UTILS_WS"
        [ ! -d .catkin_tools ] && catkin init
        enable_env_cache "$ROS_UTILS_WS"
        catkin build --force-color $CATKIN_JOBS --cmake-args "${CMAKE_ARGS[@]}"
    )
}

case "$TARGET" in
    all)
        build_ego_planner
        build_gcopter
        build_ros_utils
        ;;
    ego-planner|ego_planner|ego)
        build_ego_planner
        ;;
    gcopter)
        build_gcopter
        ;;
    ros-utils|ros_utils)
        build_ros_utils
        ;;
    *)
        usage
        exit 1
        ;;
esac
