#!/usr/bin/env bash
set -euo pipefail

# 路径配置
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EGO_PLANNER_WS="$ROOT/ros_ws/ego-planner-sfc"
ROS_UTILS_WS="$ROOT/ros_ws/ros_utils"
SFC_GENERATOR_DIR="$ROOT/tools/sfc_generator"

# 创建运行日志目录
PROJECT_ROOT="$(cd "$ROOT/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs/building/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/main.log") 2>&1

DEFAULT_TARGET="all"  # all | sfc | ego-planner | ros-utils
TARGET="${1:-$DEFAULT_TARGET}"

usage() {
    echo "Usage: bash scripts/utils/build.sh [all|sfc|ego-planner|ros-utils]" >&2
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

build_sfc_generate() {
    require_dir "$SFC_GENERATOR_DIR"
    echo "[build] sfc_generate: $SFC_GENERATOR_DIR"
    (
        mkdir -p "$SFC_GENERATOR_DIR/build" && cd "$SFC_GENERATOR_DIR/build"
        cmake .. -DCMAKE_BUILD_TYPE=Release \
                 -DCMAKE_COLOR_MAKEFILE=ON \
                 -DCMAKE_CXX_FLAGS="-fdiagnostics-color=always"
        CLICOLOR_FORCE=1 make -j"${NPROC}"
    )
    local bin_path="$SFC_GENERATOR_DIR/bin/sfc_generate"
    if [ -x "$bin_path" ]; then
        echo "[build] sfc_generate → $bin_path"
    else
        echo "[build] ERROR: sfc_generate binary not found at $bin_path" >&2
        exit 1
    fi
}

case "$TARGET" in
    all)
        build_sfc_generate
        build_ego_planner
        build_ros_utils
        ;;
    sfc|sfc-generate|sfc_generate)
        build_sfc_generate
        ;;
    ego-planner|ego_planner|ego)
        build_ego_planner
        ;;
    ros-utils|ros_utils)
        build_ros_utils
        ;;
    *)
        usage
        exit 1
        ;;
esac
