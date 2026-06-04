#!/bin/bash
set -euo pipefail

REAL_USER=${SUDO_USER:-$USER}
REAL_HOME=$(getent passwd "$REAL_USER" | cut -d: -f6)

# ================= 配置项 =================
IMAGE_NAME="gs-collection-v1:latest"
CONTAINER_NAME="gs-collection-v1"

PROJECT_NAME="GS-Collection-V1"
PROJECT_DIR="${REAL_HOME}/workspace/${PROJECT_NAME}"
# =========================================

echo "🚀 准备启动容器: $CONTAINER_NAME ..."

# 1. 检查项目目录是否存在
if [ ! -d "${PROJECT_DIR}" ]; then
    echo "⚠️  警告: 项目目录不存在: ${PROJECT_DIR}"
    echo "   请确保路径正确！"
    exit 1
fi

# 2. 允许 X11 转发，解决 Rviz / GUI 权限问题
echo "   -> 配置显示权限 (xhost)..."
if command -v xhost >/dev/null 2>&1; then
    xhost +local:root > /dev/null
else
    echo "⚠️  警告: 未找到 xhost，GUI 程序可能无法显示"
fi

# 3. 清理旧容器
if [ "$(docker ps -aq -f name=^/${CONTAINER_NAME}$)" ]; then
    echo "   -> 发现同名旧容器，正在清理..."
    docker rm -f "${CONTAINER_NAME}" > /dev/null
fi


# 4. 后台启动新容器
echo "   -> 正在创建新容器..."

docker run -it -d \
    --gpus all \
    --name "${CONTAINER_NAME}" \
    --net=host \
    --ipc=host \
    -e "NVIDIA_DRIVER_CAPABILITIES=all" \
    -e "DISPLAY=${DISPLAY:-:0}" \
    -e "QT_X11_NO_MITSHM=1" \
    -v "/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    -v "${REAL_HOME}/.ssh:/root/.ssh:rw" \
    -v "${PROJECT_DIR}:/workspace/${PROJECT_NAME}:rw" \
    "${IMAGE_NAME}" \
    /bin/bash

echo "✅ 新容器已在后台运行！"
echo "👉 使用 ./container_bash.sh 进入容器"
