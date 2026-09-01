#!/bin/bash
set -euo pipefail

# ================= 配置项 =================
IMAGE_NAME="gs-collection:latest"
PROJECT_NAME="GS-Collection"

REAL_USER=${SUDO_USER:-$USER}
REAL_HOME=$(getent passwd "$REAL_USER" | cut -d: -f6)
REAL_UID=$(id -u "$REAL_USER")
REAL_GID=$(id -g "$REAL_USER")
CONTAINER_NAME="gs-collection-${REAL_USER}"
# =========================================

echo "准备启动容器: $CONTAINER_NAME ..."
echo "  -> 运行身份: ${REAL_USER} (uid=${REAL_UID} gid=${REAL_GID})"

# 1. 从脚本位置推导项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(realpath "$SCRIPT_DIR/../..")"

# 2. 检查数据集目录是否存在
DATASETS_DIR="${DATASETS_DIR:-}"
DATASETS_VOLUME_OPT=""
if [ -n "${DATASETS_DIR}" ] && [ -d "${DATASETS_DIR}" ]; then
    DATASETS_VOLUME_OPT="-v ${DATASETS_DIR}:${DATASETS_DIR}:rw"
elif [ -n "${DATASETS_DIR}" ]; then
    echo "  -> 警告: 数据集目录不存在: ${DATASETS_DIR}"
fi

# 3. 允许 X11 转发
echo "  -> 配置显示权限 (xhost)..."
if command -v xhost >/dev/null 2>&1; then
    xhost +local: > /dev/null
else
    echo "  警告: 未找到 xhost，GUI 程序可能无法显示"
fi

# 4. 清理旧容器
if [ "$(docker ps -aq -f name=^/${CONTAINER_NAME}$)" ]; then
    echo "  -> 发现同名旧容器，正在清理..."
    docker rm -f "${CONTAINER_NAME}" > /dev/null
fi

# 5. 后台启动新容器
echo "  -> 正在创建新容器..."
DOCKER_GID=$(getent group docker | cut -d: -f3)

docker run -it -d \
    --gpus all \
    --name "${CONTAINER_NAME}" \
    --net=host \
    --ipc=host \
    --user "${REAL_UID}:${REAL_GID}" \
    --group-add ${DOCKER_GID} \
    -e "HOME=/home/${REAL_USER}" \
    -e "USER=${REAL_USER}" \
    -e "NVIDIA_DRIVER_CAPABILITIES=all" \
    -e "DISPLAY=${DISPLAY:-:0}" \
    -e "QT_X11_NO_MITSHM=1" \
    -e "NO_AT_BRIDGE=1" \
    -e "MPLBACKEND=Agg" \
    -v "/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    -v "/etc/localtime:/etc/localtime:ro" \
    -v "/etc/passwd:/etc/passwd:ro" \
    -v "/etc/group:/etc/group:ro" \
    -v "${REAL_HOME}/.ssh:/home/${REAL_USER}/.ssh:rw" \
    -v "${PROJECT_DIR}:/workspace/${PROJECT_NAME}:rw" \
    ${DATASETS_VOLUME_OPT} \
    -v /var/run/docker.sock:/var/run/docker.sock \
    "${IMAGE_NAME}" \
    /bin/bash

echo "  -> 新容器已在后台运行！"

# 6. 为用户创建 home 目录并初始化环境
echo "  -> 初始化用户环境..."
docker exec -u 0 "${CONTAINER_NAME}" bash -c "
    USER_NAME='${REAL_USER}'
    USER_UID=${REAL_UID}
    USER_GID=${REAL_GID}
    USER_HOME=/home/\${USER_NAME}
    mkdir -p \${USER_HOME}/.config
    chown -R \${USER_UID}:\${USER_GID} \${USER_HOME}
    chmod 755 /root

    if [ ! -f \${USER_HOME}/.bashrc ]; then
        cp /root/.bashrc \${USER_HOME}/.bashrc
    fi
    
    if ! grep -q 'setup.bash' \${USER_HOME}/.bashrc 2>/dev/null; then
        echo 'source /opt/ros/noetic/setup.bash' >> \${USER_HOME}/.bashrc
    fi

    chown -R \${USER_UID}:\${USER_GID} \${USER_HOME}
"

echo "  -> 使用 ./container_bash.sh 进入容器"
echo
