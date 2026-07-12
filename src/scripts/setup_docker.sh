#!/bin/bash
set -e

# 1. 安装基础工具
echo "[1/8] 安装基础工具..."
sudo apt update
sudo apt install -y ca-certificates curl gnupg lsb-release software-properties-common


# 2. 添加 Docker 阿里云源
echo "[2/8] 添加 Docker 阿里云源..."
sudo mkdir -p /usr/share/keyrings

curl -fsSL https://mirrors.aliyun.com/docker-ce/linux/ubuntu/gpg \
    | sudo gpg --dearmor --yes -o /usr/share/keyrings/docker-archive-keyring.gpg

echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] \
https://mirrors.aliyun.com/docker-ce/linux/ubuntu $(lsb_release -cs) stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null


# 3. 安装 Docker
echo "[3/8] 安装 Docker Engine 和 Compose 插件..."
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin


# 4. 添加 NVIDIA Container Toolkit 源
echo "[4/8] 添加 NVIDIA Container Toolkit 源..."
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null


# 5. 安装 NVIDIA Docker 支持
echo "[5/8] 安装 NVIDIA Docker 支持..."
sudo apt update
sudo apt install -y nvidia-docker2


# 6. 配置 Docker daemon.json
echo "[6/8] 配置 Docker 镜像加速、NVIDIA runtime 和 data-root..."

sudo mkdir -p /etc/docker
sudo mkdir -p /home/docker_data

sudo tee /etc/docker/daemon.json > /dev/null <<EOF
{
    "registry-mirrors": [
        "https://docker.1ms.run",
        "https://docker.hlmirror.com"
    ],
    "default-runtime": "nvidia",
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
        }
    },
    "data-root": "/home/docker_data"
}
EOF


# 7. 配置 Docker daemon 代理
sudo mkdir -p /etc/systemd/system/docker.service.d
sudo tee /etc/systemd/system/docker.service.d/http-proxy.conf > /dev/null <<EOF
[Service]
Environment="HTTP_PROXY=http://127.0.0.1:7890"
Environment="HTTPS_PROXY=http://127.0.0.1:7890"
Environment="NO_PROXY=localhost,127.0.0.1,::1"
EOF 


# 8. 重启 Docker
echo "[7/8] 重启 Docker 服务..."
sudo systemctl daemon-reload
sudo systemctl restart docker


# 9. 设置用户权限
echo "[8/8] 配置当前用户免 sudo 使用 Docker..."
sudo usermod -aG docker "$USER"

if ! grep -q "xhost +local:docker" ~/.bashrc 2>/dev/null; then
    echo "xhost +local:docker > /dev/null 2>&1" >> ~/.bashrc
fi

echo "======================================"
echo "Docker 安装与配置完成！"
echo "当前用户：$USER"
echo "======================================"
echo ""

echo "当前 Docker 镜像源："
sudo docker info | grep "Registry Mirrors" -A 10 || true
echo ""

echo "正在自动测试 Docker GPU 容器..."
echo "使用镜像：nvidia/cuda:12.2.0-base-ubuntu22.04"
echo "如果本机没有该镜像，会自动拉取。"
echo ""

sudo docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi

echo ""
echo "======================================"
echo "GPU 容器测试完成！"
echo "重启即可生效：sudo reboot"
echo "======================================"