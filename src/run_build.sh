#!/bin/bash

# 编译目标
BUILD_TARGET="all"  # all | gcopter | ros-utils

# 初始化 Docker 容器环境
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/scripts/container_create.sh"
if [ $? -ne 0 ]; then
    echo -e "容器创建失败，请检查 Docker 状态！"
    exit 1
fi

# 在容器内启动编译流程
docker exec -it gs-collection-v1 bash -c "
    source /opt/ros/noetic/setup.bash
    source /opt/gscollv1/bin/activate
    cd /workspace/GS-Collection-V1/src && bash scripts/build.sh $BUILD_TARGET
"
