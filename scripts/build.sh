#!/bin/bash
# build.sh — 在容器内编译 catkin 工作区（SUPER 规划器 + ros_utils）

# 用法: bash scripts/build.sh [--clean | --rebuild] [all|super|ros-utils]
#   --clean     只清理编译产物（build/devel/logs/.catkin_tools），不编译
#   --rebuild   先清理再重新编译
#   缺省        增量编译
#   all|super|ros-utils   默认 all

set -euo pipefail

usage() {
    echo "Usage: build.sh [--clean | --rebuild] [all|super|ros-utils]" >&2
    exit 1
}

MODE="build"  # build | clean | rebuild
TARGET="all"  # all | super | ros-utils
CONTAINER_NAME="zero-foundry-${SUDO_USER:-$USER}"

case "${1:-}" in
    --clean)
        MODE="clean"
        TARGET="${2:-all}"
        ;;
    --rebuild)
        MODE="rebuild"
        TARGET="${2:-all}"
        ;;
    --help|-h)
        usage
        ;;
    "")
        # 无参数：默认编译全部
        ;;
    -*)
        echo "错误: 未知参数 '${1:-}'" >&2
        usage
        ;;
    *)
        # 直接传编译目标
        TARGET="$1"
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 强制重建容器
bash "$SCRIPT_DIR/utils/container_create.sh"

if [[ "$MODE" == "clean" || "$MODE" == "rebuild" ]]; then
    echo "[info] 清理编译产物"
    docker exec -it "$CONTAINER_NAME" bash -c "
        for ws in planner/SUPER ros_utils; do
            echo \"[clean] \$ws ...\"
            rm -rf /workspace/ZeroFoundry/runtime/\$ws/{build,devel,logs,.catkin_tools} 2>/dev/null
            echo '  -> cleaned.'
        done
    "
fi

if [[ "$MODE" == "clean" ]]; then
    echo "[info] --clean: 仅清理，跳过编译"
    exit 0
fi

# 容器内的 catkin 编译逻辑
BUILD_SCRIPT="$(cat <<'BUILD_EOF'
set -euo pipefail

# ROS Noetic 的 profile.d/10.roslaunch.sh 直接引用未定义的 ROS_MASTER_URI，
# nounset 下 source setup.bash 会致命退出，故仅在 source 期间关闭 -u
set +u
source /opt/ros/noetic/setup.bash
set -u
source /opt/zero-foundry/bin/activate

TARGET="${1:-all}"  # all | super | ros-utils
PROJECT_ROOT="/workspace/ZeroFoundry"
ROOT="$PROJECT_ROOT/runtime"
SUPER_WS="$ROOT/planner/SUPER"
ROS_UTILS_WS="$ROOT/ros_utils"

LOG_DIR="$PROJECT_ROOT/logs/build/$(date +%Y%m%d_%H%M%S)"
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

build_super() {
    require_dir "$SUPER_WS"
    echo "[build] super workspace: $SUPER_WS"
    (
        cd "$SUPER_WS"
        [ ! -d .catkin_tools ] && catkin --force-color init
        catkin config --log-space "$LOG_DIR/super"
        enable_env_cache "$SUPER_WS"
        # 只构建采集需要的包（mission_planner 是上游演示，需要 mavros_msgs，镜像里已装）
        local packages=("$@")
        if [ ${#packages[@]} -eq 0 ]; then
            packages=(super_planner perfect_drone_sim rviz_plugins mission_planner)
        fi
        catkin --force-color build $CATKIN_JOBS "${packages[@]}" --cmake-args "${CMAKE_ARGS[@]}"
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
        build_super
        build_ros_utils
        ;;
    super)
        build_super
        ;;
    ros-utils|ros_utils)
        build_ros_utils
        ;;
    *)
        echo "Usage: build.sh [all|super|ros-utils]" >&2
        exit 1
        ;;
esac
BUILD_EOF
)"

docker exec -it "$CONTAINER_NAME" bash -c "$BUILD_SCRIPT" build "$TARGET"
