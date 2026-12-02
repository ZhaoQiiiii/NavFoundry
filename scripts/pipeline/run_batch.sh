#!/usr/bin/env bash
# 批次入口：prepare 冻结计划，run 依次运行各组；同一批次恢复沿用已有 Run ID。
# PIPELINE_PYTHON 指向部署环境的 Python；数据路径由参数/配置提供，脚本不保存密钥。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset.batch "$@"
