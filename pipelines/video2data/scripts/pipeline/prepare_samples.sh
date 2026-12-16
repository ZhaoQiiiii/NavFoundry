#!/usr/bin/env bash
# 来源准备入口：按计划有界取样，保存原始来源与哈希，不触发标注。
# PIPELINE_PYTHON 指向部署环境的 Python；数据路径由参数/配置提供，脚本不保存密钥。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m video2data.shared.tasks.acquisition.web_video_ingest.sample_sets "$@"
