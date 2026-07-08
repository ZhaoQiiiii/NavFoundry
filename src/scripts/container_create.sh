#!/bin/bash
set -euo pipefail

REAL_USER=${SUDO_USER:-$USER}
REAL_HOME=$(getent passwd "$REAL_USER" | cut -d: -f6)
REAL_UID=$(id -u "$REAL_USER")
REAL_GID=$(id -g "$REAL_USER")

# ================= 配置项 =================
IMAGE_NAME="gs-collection:latest"
CONTAINER_NAME="gs-collection"

PROJECT_NAME="GS-Collection"
PROJECT_DIR="${REAL_HOME}/workspace/${PROJECT_NAME}"
DATASETS_DIR="${DATASETS_DIR:-$PROJECT_DIR/datasets}"
# =========================================

echo "准备启动容器: $CONTAINER_NAME ..."
echo "   -> 运行身份: ${REAL_USER} (uid=${REAL_UID} gid=${REAL_GID})"

# 1. 检查项目目录是否存在
if [ ! -d "${PROJECT_DIR}" ]; then
    echo "  警告: 项目目录不存在: ${PROJECT_DIR}"
    echo "  请确保路径正确！"
    exit 1
fi

# 2. 允许 X11 转发，解决 Rviz / GUI 权限问题
echo "   -> 配置显示权限 (xhost)..."
if command -v xhost >/dev/null 2>&1; then
    xhost +local: > /dev/null
else
    echo "  警告: 未找到 xhost，GUI 程序可能无法显示"
fi

# 3. 清理旧容器
if [ "$(docker ps -aq -f name=^/${CONTAINER_NAME}$)" ]; then
    echo "   -> 发现同名旧容器，正在清理..."
    docker rm -f "${CONTAINER_NAME}" > /dev/null
fi


# 4. 后台启动新容器（以宿主机用户身份运行，解决文件权限问题）
echo "   -> 正在创建新容器..."
DOCKER_GID=$(getent group docker | cut -d: -f3)
echo "   -> Docker 组 GID: ${DOCKER_GID}"

docker run -it -d \
    --gpus all \
    --name "${CONTAINER_NAME}" \
    --net=host \
    --ipc=host \
    --user "${REAL_UID}:${REAL_GID}" \
    --group-add ${DOCKER_GID} \
    -e "HOME=/home/${REAL_USER}" \
    -e "USER=${REAL_USER}" \
    -e "HOST_PROJECT_DIR=${PROJECT_DIR}" \
    -e "CONTAINER_PROJECT_DIR=/workspace/${PROJECT_NAME}" \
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
    -v "${DATASETS_DIR}:${DATASETS_DIR}:rw" \
    -v /var/run/docker.sock:/var/run/docker.sock \
    "${IMAGE_NAME}" \
    /bin/bash


# 5. 为用户创建 home 目录并初始化 .bashrc
echo "   -> 初始化用户环境..."
docker exec -u 0 "${CONTAINER_NAME}" bash -c "
    USER_NAME='${REAL_USER}'
    USER_UID=${REAL_UID}
    USER_GID=${REAL_GID}
    USER_HOME=/home/\${USER_NAME}

    mkdir -p \${USER_HOME}
    cat > \${USER_HOME}/.bashrc << 'BASHRC'
source /opt/ros/noetic/setup.bash
source /opt/diffrobot/bin/activate
BASHRC
    chown -R \${USER_UID}:\${USER_GID} \${USER_HOME}

    # 允许非 root 用户穿透 /root 目录（venv python symlink 最终指向 /root/.local/...）
    chmod 755 /root

    echo '用户环境初始化完成'
"

echo "   -> 新容器已在后台运行！"
echo "   -> 使用 ./container_bash.sh 进入容器"
