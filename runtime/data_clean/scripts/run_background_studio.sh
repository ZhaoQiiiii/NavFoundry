#!/usr/bin/env bash
# 本机操作页。凭据只在启动时输入或从环境读取，不写入配置文件。
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PIPELINE_PYTHON:-python3}" -m review.background_studio "$@"
