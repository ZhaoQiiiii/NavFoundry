#!/bin/bash
set -euo pipefail

CLEAN_FIRST=false
BUILD_TARGET="all"  # all | sfc | ego-planner | ros-utils

if [[ "${1:-}" == "--clean" ]]; then
    CLEAN_FIRST=true
    BUILD_TARGET="${2:-all}"
fi


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/container_create.sh"


DOCKER_CMD=(
    "source /opt/ros/noetic/setup.bash;"
    "source /opt/diffrobot/bin/activate;"
)

if $CLEAN_FIRST; then
    DOCKER_CMD+=(
        "echo '=== 清理 + 编译 (--clean) ===';"
        "for ws in ros_ws/ego-planner-sfc ros_ws/ros_utils; do"
        "  echo \"[clean] \$ws ...\";"
        "  rm -rf /workspace/GS-Collection/src/\$ws/{build,devel,logs,.catkin_tools} 2>/dev/null;"
        "  echo '  -> cleaned.';"
        "done;"
        "echo '[clean] sfc_generator ...';"
        "rm -rf /workspace/GS-Collection/src/tools/sfc_generator/{build,bin} 2>/dev/null;"
        "echo '  -> cleaned.';"
    )
fi

DOCKER_CMD+=(
    "cd /workspace/GS-Collection/src;"
    "bash scripts/utils/build.sh $BUILD_TARGET;"
)

docker exec -it gs-collection bash -c "${DOCKER_CMD[*]}"