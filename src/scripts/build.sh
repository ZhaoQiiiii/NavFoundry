#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EGO_PLANNER_WS="$ROOT/ros_ws/EGO-Planner"
ROS_UNITY_BRIDGE_WS="$ROOT/ros_ws/ROS-Unity_bridge"
ROS_UTILS_WS="$ROOT/ros_ws/ros_utils"

DEFAULT_TARGET="all"  # all | ego-planner | ros-unity-bridge | ros-utils
TARGET="${1:-$DEFAULT_TARGET}"

usage() {
    echo "Usage: bash scripts/build.sh [all|ego-planner|ros-unity-bridge|ros-utils]" >&2
}

require_dir() {
    local dir="$1"
    if [[ ! -d "$dir" ]]; then
        echo "Directory not found: $dir" >&2
        exit 1
    fi
}

# ---------- ccache support ----------
if command -v ccache &>/dev/null; then
    export CCACHE_DIR="${CCACHE_DIR:-$HOME/.ccache}"
    export CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-10G}"
    CCACHE_FLAGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
    echo "[info] ccache enabled (max ${CCACHE_MAXSIZE}, dir ${CCACHE_DIR})"
else
    CCACHE_FLAGS=""
    echo "[info] ccache not found — install 'ccache' for faster rebuilds" >&2
fi

# ---------- shared cmake args ----------
# -Wl,--as-needed  : skip linking unused shared libs
# -Wl,-s           : strip debug symbols in release (faster linking)
CMAKE_ARGS=(
    -DCMAKE_EXPORT_COMPILE_COMMANDS=1
    -DPYTHON_EXECUTABLE=/usr/bin/python3
    -DCMAKE_CXX_FLAGS="-Wl,--as-needed"
    $CCACHE_FLAGS
)

NPROC="$(nproc)"
CATKIN_JOBS="-j${NPROC} -p${NPROC}"

# ---------- env cache helper ----------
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
        catkin build $CATKIN_JOBS --cmake-args "${CMAKE_ARGS[@]}"
    )
}

build_ros_unity_bridge() {
    require_dir "$ROS_UNITY_BRIDGE_WS"
    echo "[build] ros-unity-bridge workspace: $ROS_UNITY_BRIDGE_WS"
    (
        cd "$ROS_UNITY_BRIDGE_WS"
        [ ! -d .catkin_tools ] && catkin init
        enable_env_cache "$ROS_UNITY_BRIDGE_WS"
        catkin build $CATKIN_JOBS --cmake-args "${CMAKE_ARGS[@]}"
    )
}

build_ros_utils() {
    require_dir "$ROS_UTILS_WS"
    echo "[build] ros_utils workspace: $ROS_UTILS_WS"
    (
        cd "$ROS_UTILS_WS"
        [ ! -d .catkin_tools ] && catkin init
        enable_env_cache "$ROS_UTILS_WS"
        catkin build $CATKIN_JOBS --cmake-args "${CMAKE_ARGS[@]}"
    )
}


case "$TARGET" in
    all)
        build_ego_planner
        build_ros_unity_bridge
        build_ros_utils
        ;;
    ego-planner|ego_planner)
        build_ego_planner
        ;;
    ros-unity-bridge|ros_unity_bridge)
        build_ros_unity_bridge
        ;;
    ros-utils|ros_utils)
        build_ros_utils
        ;;
    *)
        usage
        exit 1
        ;;
esac