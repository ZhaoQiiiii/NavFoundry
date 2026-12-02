#!/usr/bin/env bash
# 只读汇总：从发布清单和验收记录统计数量、耗时，不把待完成配额算成成果。
# PIPELINE_PYTHON 指向部署环境的 Python；数据路径由参数/配置提供，脚本不保存密钥。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
exec "${PIPELINE_PYTHON:-python3}" -m drone_pipeline.tasks.evaluation.dataset_statistics.batch_report "$@"
