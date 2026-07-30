#!/usr/bin/env bash
set -euo pipefail

# 读取编译模式
DEFAULT_TARGET="all"  # all | ego-planner | gcopter | ros-utils
TARGET="${1:-$DEFAULT_TARGET}"

usage() {
    echo "Usage: bash scripts/utils/build.sh [all|ego-planner|gcopter|ros-utils]" >&2
}

# 读取路径配置
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PLANNER_WS="$ROOT/ros_ws/planner"
ROS_UTILS_WS="$ROOT/ros_ws/ros_utils"
PROJECT_ROOT="$(cd "$ROOT/.." && pwd)"

LOG_ROOT="$PROJECT_ROOT/logs/building"
LOG_DIR="$LOG_ROOT/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "[info] Build logs → $LOG_DIR"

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
    -DPCAP_FOUND=TRUE
    -DPNG_FOUND=TRUE
    -DLIBUSB_1_0_FOUND=TRUE
    -Wno-dev
    $CCACHE_FLAGS
)

NPROC="$(nproc)"
CATKIN_JOBS="-j${NPROC} -p${NPROC}"


enable_env_cache() {
    local ws="$1"
    (
        cd "$ws"
        if ! grep -q 'use_env_cache: true' .catkin_tools/profiles/default/build.yaml 2>/dev/null; then
            catkin --force-color config --env-cache
            echo "[info] env-cache enabled for $(basename "$ws")"
        fi
    )
}

build_planner() {
    require_dir "$PLANNER_WS"
    echo "[build] planner workspace: $PLANNER_WS"
    (
        cd "$PLANNER_WS"
        [ ! -d .catkin_tools ] && catkin --force-color init
        catkin config --log-space "$LOG_DIR/planner"
        enable_env_cache "$PLANNER_WS"
        catkin --force-color build $CATKIN_JOBS --cmake-args "${CMAKE_ARGS[@]}" "${@}"
    )
}

build_ros_utils() {
    require_dir "$ROS_UTILS_WS"
    echo "[build] ros_utils workspace: $ROS_UTILS_WS"
    (
        cd "$ROS_UTILS_WS"
        [ ! -d .catkin_tools ] && catkin --force-color init
        catkin config --log-space "$LOG_DIR/ros_utils"
        enable_env_cache "$ROS_UTILS_WS"
        catkin --force-color build $CATKIN_JOBS --cmake-args "${CMAKE_ARGS[@]}"
    )
}

case "$TARGET" in
    all)
        build_planner
        build_ros_utils
        ;;
    ego-planner|ego_planner)
        build_planner ego_planner
        ;;
    gcopter)
        build_planner gcopter
        ;;
    ros-utils|ros_utils)
        build_ros_utils
        ;;
    *)
        usage
        exit 1
        ;;
esac
