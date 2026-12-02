#!/usr/bin/env bash
# 单次运行页面：展示视频、完整 Caption 和轨迹；模型计算由阶段入口负责。
# PIPELINE_PYTHON 指向部署环境的 Python；数据路径由参数/配置提供，脚本不保存密钥。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.workflows.web_video_to_dataset serve "$@"
