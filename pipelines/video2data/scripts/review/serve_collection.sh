#!/usr/bin/env bash
# 多数据集只读页面：读取已有发布结果，不启动计算、不修改复核状态。
# PIPELINE_PYTHON 指向部署环境的 Python；数据路径由参数/配置提供，脚本不保存密钥。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m video2data.web.backend.collection "$@"
