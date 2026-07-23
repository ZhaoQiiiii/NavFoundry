#!/usr/bin/env bash
set -euo pipefail

# 用法: 
# - bash scripts/setup_venv.sh
# - bash scripts/setup_venv.sh --force

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"
PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

if ! command -v uv &>/dev/null; then
    echo "[info] 未找到 uv，自动安装..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

    if ! command -v uv &>/dev/null; then
        echo "[error] uv 安装失败，请手动安装"
        echo " curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi

    echo "[info] uv 安装成功"
fi

if [[ "${1:-}" == "--force" && -d "$VENV_DIR" ]]; then
    echo "[info] --force: remove old .venv"
    rm -rf "$VENV_DIR"
fi

echo "[info] 创建虚拟环境: $VENV_DIR (Python 3.10)"
uv venv --python "$(command -v python3)" "$VENV_DIR"

echo "[info] 安装依赖 (镜像: $PIP_MIRROR)"
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    --index-url "$PIP_MIRROR" \
    numpy==2.2.6 \
    scipy==1.15.3 \
    "openai>=1.0" \
    "Pillow>=9.0"

echo "[done] 虚拟环境已成功创建！"