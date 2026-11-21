#!/bin/bash
set -euo pipefail

# 一键构建：宿主 .venv → Docker 镜像 → 容器内 catkin 编译
# 用法: bash scripts/build.sh
# 单步执行（含参数，如 --force / --rebuild）:
#   bash scripts/utils/setup_venv.sh [--force]
#   bash scripts/utils/build_image.sh [base|splat-transform|all] [--force]
#   bash scripts/utils/build_code.sh [--clean|--rebuild] [all|gcopter|ros-utils]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/utils/setup_venv.sh"
bash "$SCRIPT_DIR/utils/build_image.sh"
bash "$SCRIPT_DIR/utils/build_code.sh"
