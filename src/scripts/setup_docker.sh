#!/bin/bash
set -e

PROXY_HOST="${DOCKER_PROXY_HOST:-127.0.0.1}"
PROXY_PORT="${DOCKER_PROXY_PORT:-7890}"
REGISTRY_MIRRORS="${DOCKER_MIRRORS:-https://docker.1ms.run}"
NO_PROXY_EXTRA="${DOCKER_NO_PROXY_EXTRA:-}"

echo "[1/9] 安装基础工具..."
sudo apt update
sudo apt install -y ca-certificates curl gnupg lsb-release software-properties-common


echo "[2/9] 添加 Docker 阿里云源..."
sudo mkdir -p /usr/share/keyrings

curl -fsSL https://mirrors.aliyun.com/docker-ce/linux/ubuntu/gpg \
    | sudo gpg --dearmor --yes -o /usr/share/keyrings/docker-archive-keyring.gpg

echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] \
https://mirrors.aliyun.com/docker-ce/linux/ubuntu $(lsb_release -cs) stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null


echo "[3/9] 安装 Docker Engine 和 Compose 插件..."
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin


echo "[4/9] 添加 NVIDIA Container Toolkit 源..."
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null


echo "[5/9] 安装 NVIDIA Docker 支持..."
sudo apt update
sudo apt install -y nvidia-docker2


echo "[6/9] 配置 Docker daemon（NVIDIA runtime、data-root）..."
sudo mkdir -p /etc/docker
sudo mkdir -p /home/docker_data

if [ -n "$REGISTRY_MIRRORS" ]; then
    MIRROR_JSON="["
    for m in $REGISTRY_MIRRORS; do
        MIRROR_JSON="${MIRROR_JSON}\"$m\", "
    done
    MIRROR_JSON="${MIRROR_JSON%, }]"
else
    MIRROR_JSON="[]"
fi

sudo tee /etc/docker/daemon.json > /dev/null <<EOF
{
    "registry-mirrors": $MIRROR_JSON,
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


echo "[7/9] 配置 Docker daemon 代理"
if [ -n "$PROXY_HOST" ] && [ -n "$PROXY_PORT" ]; then
    sudo mkdir -p /etc/systemd/system/docker.service.d
    NO_PROXY_DOMAINS="localhost,127.0.0.1,::1"

    for m in $REGISTRY_MIRRORS; do
        domain=$(echo "$m" | sed -E 's|^https?://([^/:]+).*|\1|')
        if [ -n "$domain" ]; then
            NO_PROXY_DOMAINS="$NO_PROXY_DOMAINS,$domain"

            suffix=$(echo "$domain" | sed -E 's/^[^.]+\.(.*)$/.\1/')
            [ "$suffix" != ".$domain" ] && NO_PROXY_DOMAINS="$NO_PROXY_DOMAINS,$suffix"
        fi
    done

    [ -n "$NO_PROXY_EXTRA" ] && NO_PROXY_DOMAINS="$NO_PROXY_DOMAINS,$NO_PROXY_EXTRA"

    sudo tee /etc/systemd/system/docker.service.d/http-proxy.conf > /dev/null <<EOF
[Service]
Environment="HTTP_PROXY=http://${PROXY_HOST}:${PROXY_PORT}"
Environment="HTTPS_PROXY=http://${PROXY_HOST}:${PROXY_PORT}"
Environment="NO_PROXY=${NO_PROXY_DOMAINS}"
EOF
fi


echo "[8/9] 禁用 IPv6"
if [ "$DISABLE_IPV6" != "false" ]; then
    sudo sysctl -w net.ipv6.conf.all.disable_ipv6=1 > /dev/null
    sudo sysctl -w net.ipv6.conf.default.disable_ipv6=1 > /dev/null

    sudo tee /etc/sysctl.d/99-disable-ipv6.conf > /dev/null <<'SYSCTL_EOF'
net.ipv6.conf.all.disable_ipv6 = 1
net.ipv6.conf.default.disable_ipv6 = 1
SYSCTL_EOF
fi


echo "[9/9] 重启 Docker 服务..."
sudo systemctl daemon-reload
sudo systemctl restart docker

echo "配置当前用户免 sudo 使用 Docker..."
sudo usermod -aG docker "$USER"

if ! grep -q "xhost +local:docker" ~/.bashrc 2>/dev/null; then
    echo "xhost +local:docker > /dev/null 2>&1" >> ~/.bashrc
fi


echo "======================================"
echo "Docker 安装与配置完成！"
echo "当前用户：$USER"
echo "======================================"
echo ""
echo "Registry Mirrors:"
sudo docker info 2>/dev/null | grep "Registry Mirrors" -A 10 || true
echo ""

echo ""
echo "======================================"
echo "重启系统生效：sudo reboot"
echo "======================================"
