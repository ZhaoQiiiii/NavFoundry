#!/bin/bash
# build.sh — 在容器内编译 catkin 工作区（SUPER 规划器）

# 用法: bash pipelines/scene2data/scripts/build.sh [--clean | --rebuild] [all|super]
#   --clean     只清理编译产物（build/devel/logs/.catkin_tools），不编译
#   --rebuild   先清理再重新编译
#   缺省        增量编译
#   all|super   默认 all（当前仅有 SUPER 一个工作区）

set -euo pipefail

usage() {
    echo "Usage: build.sh [--clean | --rebuild] [all|super]" >&2
    exit 1
}

MODE="build"  # build | clean | rebuild
TARGET="all"  # all | super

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
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [ "${ZF_COLLECTION_CONFIG_LOADED:-}" != "1" ]; then
    exec bash "$REPO_ROOT/pipelines/scene2data/runtime/utils/config_entry.sh" exec "$0" "$@"
fi

DOCKER_EXEC_ARGS=(-i)
if [ -t 0 ] && [ -t 1 ]; then
    DOCKER_EXEC_ARGS+=(-t)
fi

# 编译固定使用开发镜像；create 会终止容器内所有进程（包括采集）后重建。
# 编译不需要 GUI，显式关闭可视化，避免 headless 环境 xhost 失败。
bash "$RUNTIME_ROOT/utils/container.sh" create --image nav-foundry:scene2data --visualization-mode off

if [[ "$MODE" == "clean" || "$MODE" == "rebuild" ]]; then
    echo "[info] 清理编译产物"
    docker exec "${DOCKER_EXEC_ARGS[@]}" "$CONTAINER_NAME" bash -c "
        for ws in SUPER; do
            echo \"[clean] \$ws ...\"
            rm -rf /workspace/NavFoundry/pipelines/scene2data/vendors/\$ws/{build,devel,logs,.catkin_tools} 2>/dev/null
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
source /opt/nav-foundry/bin/activate

TARGET="${1:-all}"  # all | super
SUPER_WS="/workspace/NavFoundry/pipelines/scene2data/vendors/SUPER"

make_log_dir() {
    local root="$1"
    mkdir -p "$root"
    local base="$root/$(date +%Y%m%d_%H%M%S)"
    local dir="$base" n=1
    while ! mkdir "$dir" 2>/dev/null; do
        dir="${base}_${n}"
        n=$((n + 1))
    done
    printf '%s\n' "$dir"
}

LOG_DIR="$(make_log_dir /workspace/NavFoundry/pipelines/scene2data/logs)"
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

JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"
echo "[info] jobs: -j${JOBS} -p${JOBS}"
CATKIN_JOBS="-j${JOBS} -p${JOBS}"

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

case "$TARGET" in
    all|super)
        build_super
        ;;
    *)
        echo "Usage: build.sh [all|super]" >&2
        exit 1
        ;;
esac
BUILD_EOF
)"

docker exec "${DOCKER_EXEC_ARGS[@]}" -e "JOBS=${JOBS:-}" "$CONTAINER_NAME" bash -c "$BUILD_SCRIPT" build "$TARGET"
