#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EGO_PLANNER_WS="$ROOT/ros_ws/EGO-Planner-v3"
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


build_ego_planner() {
    require_dir "$EGO_PLANNER_WS"
    echo "[build] ego-planner workspace: $EGO_PLANNER_WS"
    (
        cd "$EGO_PLANNER_WS"
        [ ! -d .catkin_tools ] && catkin init
        catkin build -j$(nproc) -p$(nproc) --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=1 -DPYTHON_EXECUTABLE=/usr/bin/python3
    )
}

build_ros_unity_bridge() {
    require_dir "$ROS_UNITY_BRIDGE_WS"
    echo "[build] ros-unity-bridge workspace: $ROS_UNITY_BRIDGE_WS"
    (
        cd "$ROS_UNITY_BRIDGE_WS"
        [ ! -d .catkin_tools ] && catkin init
        catkin build -j$(nproc) -p$(nproc) --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=1 -DPYTHON_EXECUTABLE=/usr/bin/python3
    )
}

build_ros_utils() {
    require_dir "$ROS_UTILS_WS"
    echo "[build] ros_utils workspace: $ROS_UTILS_WS"
    (
        cd "$ROS_UTILS_WS"
        [ ! -d .catkin_tools ] && catkin init
        catkin build -j$(nproc) -p$(nproc) --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=1 -DPYTHON_EXECUTABLE=/usr/bin/python3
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