#!/bin/bash

# 注意与 container_create.sh 保持一致
REAL_USER=${SUDO_USER:-$USER}
CONTAINER_NAME="zero-foundry-${REAL_USER}"

# 检查容器是否在运行
if [ ! "$(docker ps -q -f name=${CONTAINER_NAME})" ]; then
    echo "  错误：容器 ${CONTAINER_NAME} 未运行！"
    echo "  请先执行 ./utils/container_create.sh 启动容器。"
    exit 1
fi

# 进入容器
docker exec -it "${CONTAINER_NAME}" bash
