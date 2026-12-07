#!/usr/bin/env bash
# 本机操作页。凭据只在启动时输入或从环境读取，不写入配置文件。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m video2data.web.backend.background_studio "$@"
