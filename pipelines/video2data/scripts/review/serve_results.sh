#!/usr/bin/env bash
# 当前 Run 页面：展示四阶段结果与当前 Run 血缘；模型计算由阶段入口负责。
# PIPELINE_PYTHON 指向部署环境的 Python；数据路径由参数/配置提供，脚本不保存密钥。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m video2data.core serve "$@"
