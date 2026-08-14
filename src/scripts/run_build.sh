#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: run_build.sh [--clean | --rebuild] [all|gcopter|ros-utils]" >&2
    exit 1
}

MODE="build"  # build | clean | rebuild
TARGET="all"  # all | gcopter | ros-utils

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

# 容器名带用户后缀 (本脚本不 source config.sh, 需与 container_create.sh 中的定义保持一致)
CONTAINER_NAME="gs-collection-${SUDO_USER:-$USER}"

bash "$SCRIPT_DIR/container_create.sh"

DOCKER_CMD=(
    "source /opt/ros/noetic/setup.bash;"
    "source /opt/diffrobot/bin/activate;"
)

if [[ "$MODE" == "clean" || "$MODE" == "rebuild" ]]; then
    DOCKER_CMD+=(
        "echo '=== 清理编译产物 ===';"
        "for ws in ros_ws/planner ros_ws/ros_utils; do"
        "  echo \"[clean] \$ws ...\";"
        "  rm -rf /workspace/GS-Collection/src/\$ws/{build,devel,logs,.catkin_tools} 2>/dev/null;"
        "  echo '  -> cleaned.';"
        "done;"
    )
fi

if [[ "$MODE" != "clean" ]]; then
    DOCKER_CMD+=(
        "cd /workspace/GS-Collection/src;"
        "bash scripts/utils/build.sh $TARGET;"
    )
else
    echo "[info] --clean: 仅清理，跳过编译"
fi

docker exec -it "$CONTAINER_NAME" bash -c "${DOCKER_CMD[*]}"